"""Starting, watching and stopping one VeneerCmd, with fake_veneer_cmd.py standing in for it."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
import requests

import fake_veneer_cmd
from veneer import source_process
from veneer.source_install import Stopped
from veneer.source_process import SourceStartError, UnknownScenario, scenario_argument, start_source

windows_only = pytest.mark.skipif(sys.platform != 'win32', reason='needs Windows')

HERE = Path(__file__).resolve().parent
FAKE = str(HERE / 'fake_veneer_cmd.py')
# The python.exe of a virtual environment starts another process, whose id would be reported
PYTHON = getattr(sys, '_base_executable', sys.executable)
LIMIT = 20


@pytest.fixture
def proj(tmp_path):
    path = tmp_path / 'Example.rsproj'
    path.write_bytes(b'')
    return path


@pytest.fixture
def start(monkeypatch, proj, tmp_path):
    """Starts the stand-in, behaving as told, and stops it after the test."""
    monkeypatch.setattr(source_process, '_command', lambda exe: [PYTHON, FAKE])
    monkeypatch.setenv('FAKE_ARGS', str(tmp_path / 'args.json'))
    started = []

    def begin(fake='ok', project=proj, **kwargs):
        monkeypatch.setenv('FAKE', fake)
        started.append(start_source('VeneerCmd.exe', project, **kwargs))
        return started[-1]
    yield begin
    for p in started:
        p.stop()


def wait(process, on_stage=None):
    """process.wait(), failing the test if it takes too long."""
    result = []

    def run():
        try:
            process.wait(on_stage)
            result.append(None)
        except BaseException as e:
            result.append(e)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(LIMIT)
    assert result, 'still waiting after %d s. Output: %s' % (LIMIT, process.output)
    if result[0] is not None:
        raise result[0]


def arguments(tmp_path):
    return json.loads((tmp_path / 'args.json').read_text(encoding='utf-8'))


def gone_within(pid, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if not psutil.pid_exists(pid):
            return True
        time.sleep(0.05)
    return False


@windows_only
def test_ready_then_stopped(start):
    p = start()
    stages = []
    assert p.stage in ('starting', 'opening')
    wait(p, stages.append)
    assert stages == ['starting', 'opening', 'ready'] and p.stage == 'ready'
    assert p.scenario == 'Scenario 1'
    assert p.client().status()['PID'] == p.pid
    assert 'Project Loaded' in p.output
    p.stop()
    p.stop()
    assert p.stage == 'stopped' and not psutil.pid_exists(p.pid)


@windows_only
def test_arguments(start, tmp_path, proj):
    a, b = str(tmp_path / 'A.dll'), str(tmp_path / 'B.dll')
    p = start(scenario='Dry', plugins=[a, Path(b)])
    wait(p)
    assert arguments(tmp_path) == ['-p', str(p.port), '-s', '-m', 'Dry', '-l', a + ',' + b, str(proj)]
    assert p.scenario == 'Dry'


@windows_only
def test_fewest_arguments(start, tmp_path, proj):
    p = start()
    wait(p)
    assert arguments(tmp_path) == ['-p', str(p.port), '-s', str(proj)]


def test_a_comma_in_a_plugin_path_is_refused(proj):
    with pytest.raises(ValueError, match='a,b.dll'):
        start_source('VeneerCmd.exe', proj, plugins=['a,b.dll'])


@windows_only
def test_failure_while_opening(start):
    p = start('fail-open')
    with pytest.raises(SourceStartError) as e:
        wait(p)
    assert e.value.opening and e.value.reason == 'No row with the given identifier exists[X#1]'
    assert str(e.value) == e.value.reason
    assert 'Loading project' in e.value.output
    assert p.stage == 'failed'
    p.stop()
    assert p.stage == 'failed'


@windows_only
def test_failure_before_opening(start):
    with pytest.raises(SourceStartError) as e:
        wait(start('fail-early'))
    assert not e.value.opening
    assert e.value.reason == 'System.IO.FileNotFoundException: Could not load Example.dll'


@windows_only
def test_missing_dotnet_is_reported(start):
    with pytest.raises(SourceStartError) as e:
        wait(start('no-dotnet'))
    assert e.value.reason == 'You must install .NET to run this application.'


@windows_only
def test_a_reason_over_several_lines(start):
    with pytest.raises(SourceStartError) as e:
        wait(start('multi-line'))
    assert e.value.reason == ('There was an error opening the specified project: Example.rsproj '
                              'The database is damaged')


@windows_only
@pytest.mark.parametrize('fake, reason', [
    ('late-cause', 'COULD NOT START VENEER Failed to bind to the address'),
    ('no-server', 'COULD NOT START VENEER Failed to bind to the address'),
    ('no-port', 'Veneer does not have permission to accept local-only connections on port 1 '
                'COULD NOT START VENEER ON PORT 1')])
def test_veneer_that_cannot_start(start, fake, reason):
    p = start(fake)
    with pytest.raises(SourceStartError) as e:
        wait(p)
    assert e.value.reason == reason
    assert not psutil.pid_exists(p.pid)


@pytest.mark.parametrize('lines, reason', [
    ([], ''), (['', '  '], ''), (['first', 'last', '   at Example.Main()', ''], 'last'),
    (['You must install or update .NET to run this application.', 'more'],
     'You must install or update .NET to run this application.')])
def test_reasons_from_other_output(lines, reason):
    assert source_process._reason([('out', line) for line in lines]) == reason


def test_a_reason_is_not_mixed_with_the_other_stream():
    lines = [('out', 'Unhandled exception: one'), ('err', 'noise'), ('out', 'two'), ('out', '   at X'), ('out', 'three')]
    assert source_process._reason(lines) == 'one two'


@windows_only
def test_a_veneer_too_old_to_report_its_process(start):
    p = start('no-pid')
    wait(p)
    assert p.stage == 'ready'


@windows_only
@pytest.mark.parametrize('fake', ['no-pid-unannounced', 'not-ready'])
def test_not_ready_yet(start, fake):
    p = start(fake)
    thread = threading.Thread(target=lambda: pytest.raises(Stopped, p.wait), daemon=True)
    thread.start()
    thread.join(3)
    assert thread.is_alive() and p.stage == 'opening'
    p.stop()
    thread.join(LIMIT)
    assert not thread.is_alive()


@windows_only
@pytest.mark.parametrize('answer', [[1], 'x', 5])
def test_another_program_on_the_port(monkeypatch, start, answer):
    port = fake_veneer_cmd.serve(0, None, answer=answer)
    monkeypatch.setattr(source_process, '_free_port', lambda: port)
    p = start('slow')
    with requests.Session() as session:
        assert p._ask(session) is None


@windows_only
def test_no_window_and_no_shared_input(monkeypatch, start):
    seen = {}
    real = subprocess.Popen

    def popen(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)
    monkeypatch.setattr(source_process.subprocess, 'Popen', popen)
    start()
    assert seen['creationflags'] == subprocess.CREATE_NO_WINDOW and seen['stdin'] == subprocess.PIPE


@windows_only
def test_it_fails_before_it_is_tied_to_this_program(monkeypatch, start):
    tie = source_process._tie_to_this_program

    def late(process):
        process.wait(LIMIT)
        return tie(process)
    monkeypatch.setattr(source_process, '_tie_to_this_program', late)
    with pytest.raises(SourceStartError, match='You must install .NET'):
        wait(start('no-dotnet'))


@windows_only
def test_not_ready_once_stopping(monkeypatch, start):
    p = start()
    ask, kill = p._ask, source_process.manage.kill_all_now
    stopper = threading.Thread(target=p.stop)

    def slow_kill(processes):
        time.sleep(0.5)
        kill(processes)

    def stop_after_asking(session):
        scenario = ask(session)
        if scenario is not None:
            stopper.start()
            p._stopping.wait(LIMIT)
        return scenario
    monkeypatch.setattr(source_process.manage, 'kill_all_now', slow_kill)
    monkeypatch.setattr(p, '_ask', stop_after_asking)
    with pytest.raises(Stopped):
        wait(p)
    stopper.join(LIMIT)
    assert p.stage == 'stopped'


@windows_only
def test_the_cause_can_come_after_the_failure(start):
    p = start('late-cause')
    while not any('COULD NOT' in line for line in p.output):
        time.sleep(0.02)
    assert p._failure().reason == 'COULD NOT START VENEER Failed to bind to the address'


@windows_only
def test_stop_while_it_is_failing(start):
    p = start('no-server')
    while not any('COULD NOT' in line for line in p.output):
        time.sleep(0.02)
    timer = threading.Timer(0.3, p.stop)
    timer.start()
    with pytest.raises(Stopped):
        wait(p)
    timer.join()
    assert p.stage == 'stopped'


@windows_only
def test_every_stop_waits_for_the_clean_up(monkeypatch, start):
    p = start('slow', version='6.10.0.1')
    done = []

    def slow_remove(path):
        time.sleep(0.5)
        done.append(path)
    monkeypatch.setattr(source_process, '_remove', slow_remove)
    first = threading.Thread(target=p.stop)
    first.start()
    while p.stage != 'stopped':
        time.sleep(0.01)
    p.stop()
    assert done
    first.join()


@windows_only
def test_nothing_is_left_when_it_cannot_be_watched(monkeypatch, start):
    pids = []

    def fail(popen, *args):
        pids.append(popen.pid)
        raise RuntimeError('no more threads')
    monkeypatch.setattr(source_process, 'SourceProcess', fail)
    with pytest.raises(RuntimeError):
        start('slow')
    assert not psutil.pid_exists(pids[0])


@windows_only
def test_nothing_is_left_when_killing_fails_too(monkeypatch, start):
    started = []

    def fail(popen, *args):
        started.append(popen)
        raise RuntimeError('no more threads')

    def cannot_kill(processes):
        raise RuntimeError('cannot kill')
    monkeypatch.setattr(source_process, 'SourceProcess', fail)
    monkeypatch.setattr(source_process.manage, 'kill_all_now', cannot_kill)
    with pytest.raises(RuntimeError):
        start('slow')
    started[0].wait(LIMIT)              # closing the job ended it
    assert started[0].stdin.closed and started[0].stdout.closed and started[0].stderr.closed


@windows_only
def test_not_ready_if_another_wait_saw_it_fail(monkeypatch, start):
    p = start()
    ask = p._ask

    def fail_after_asking(session):
        scenario = ask(session)
        if scenario is not None:
            p._end('failed')
        return scenario
    monkeypatch.setattr(p, '_ask', fail_after_asking)
    with pytest.raises(SourceStartError):
        wait(p)
    assert p.stage == 'failed'


@windows_only
def test_a_version_that_is_not_one(start):
    with pytest.raises(ValueError):
        start(version='unknown')


@windows_only
def test_a_proxy_setting_is_ignored(monkeypatch, start):
    for name in ('HTTP_PROXY', 'http_proxy'):
        monkeypatch.setenv(name, 'http://127.0.0.1:1')
    for name in ('NO_PROXY', 'no_proxy'):
        monkeypatch.delenv(name, raising=False)
    p = start()
    wait(p)
    assert p.stage == 'ready'


@windows_only
def test_relative_paths(monkeypatch, start, tmp_path, proj):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(source_process, '_command', lambda exe: seen.append(exe) or [PYTHON, FAKE])
    wait(start(project=proj.name, plugins=['A.dll']))
    assert seen == [str(tmp_path / 'VeneerCmd.exe')]
    assert arguments(tmp_path)[-2:] == [str(tmp_path / 'A.dll'), str(proj)]


@windows_only
def test_stop_while_opening(start):
    p = start('slow')
    timer = threading.Timer(1.5, p.stop)
    timer.start()
    began = time.time()
    with pytest.raises(Stopped):
        wait(p)
    assert time.time() - began < 1.5 + 5
    timer.join()
    assert p.stage == 'stopped' and not psutil.pid_exists(p.pid)


@windows_only
def test_stop_before_waiting(start):
    p = start('slow')
    p.stop()
    with pytest.raises(Stopped):
        wait(p)


@windows_only
def test_stopping_just_as_it_becomes_ready(monkeypatch, start):
    p = start()
    ask = p._ask

    def stop_after_asking(session):
        scenario = ask(session)
        if scenario is not None:
            p.stop()
        return scenario
    monkeypatch.setattr(p, '_ask', stop_after_asking)
    with pytest.raises(Stopped):
        wait(p)
    assert p.stage == 'stopped'


@windows_only
def test_the_job_is_closed_once_even_if_stopping_fails(monkeypatch, start):
    closed = []
    close, kill = source_process._close_job, source_process.manage.kill_all_now
    monkeypatch.setattr(source_process, '_close_job', lambda job: closed.append(job) or close(job))

    def fail(processes):
        raise OSError('access denied')
    p = start('slow')
    monkeypatch.setattr(source_process.manage, 'kill_all_now', fail)
    with pytest.raises(OSError):
        p.stop()
    monkeypatch.setattr(source_process.manage, 'kill_all_now', kill)
    p.stop()
    assert len(closed) == 1 and gone_within(p.pid, 5)


@windows_only
def test_the_port_it_moved_to_is_used(start, tmp_path):
    p = start('port-taken')
    wait(p)
    assert p.port != int(arguments(tmp_path)[1])
    assert p.client().status()['PID'] == p.pid


@pytest.fixture
def other_veneer(monkeypatch):
    """Another Veneer, already serving on the port that would be chosen."""
    env = dict(os.environ, FAKE='ok')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([PYTHON, FAKE, '-p', str(port), 'Other.rsproj'], env=env, stdout=subprocess.PIPE)
    for line in p.stdout:
        if b'Started' in line:
            break
    monkeypatch.setattr(source_process, '_free_port', lambda: port)
    yield port
    p.kill()
    p.wait()
    p.stdout.close()


@windows_only
def test_another_veneer_on_the_port_is_not_trusted(start, other_veneer):
    p = start('slow')
    result = []

    def run():
        try:
            p.wait()
            result.append('ready')
        except Stopped:
            result.append('stopped')
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(4)
    assert result == [] and p.stage == 'opening'
    p.stop()
    thread.join(LIMIT)
    assert result == ['stopped']


@windows_only
def test_it_dies_with_the_program(proj):
    code = ('import os, sys, time\nfrom veneer import source_process\n'
            'source_process._command = lambda exe: [%r, %r]\n'
            'p = source_process.start_source("VeneerCmd.exe", sys.argv[1])\n'
            'while p.stage != "opening": time.sleep(0.05)\n'       # after this it prints nothing, which would fail
            'print(p.pid, flush=True)\nsys.stdin.readline()\nos._exit(1)' % (PYTHON, FAKE))
    # Not the python.exe of a virtual environment, which ends the processes below it itself
    env = dict(os.environ, FAKE='slow', PYTHONPATH=os.pathsep.join([str(HERE.parent)] + [p for p in sys.path if p]))
    child = subprocess.Popen([PYTHON, '-c', code, str(proj)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    pid = int(child.stdout.readline())
    try:
        assert psutil.pid_exists(pid)
        child.communicate(b'\n')
        assert gone_within(pid, 5)
    finally:
        if psutil.pid_exists(pid):
            psutil.Process(pid).kill()


@windows_only
@pytest.mark.parametrize('fake', ['ok', 'fail-open'])
def test_no_standard_output(monkeypatch, start, fake):
    p = start(fake)
    monkeypatch.setattr(sys, 'stdout', None)
    monkeypatch.setattr(sys, 'stderr', None)
    if fake == 'ok':
        wait(p)
    else:
        with pytest.raises(SourceStartError):
            wait(p)
    p.stop()


@windows_only
@pytest.mark.parametrize('fake', ['ok', 'fail-open'])
def test_only_its_own_temporary_folder_goes(monkeypatch, start, tmp_path, fake):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    folder = tmp_path / 'eWater' / 'Source' / '6.10' / 'TempProjectData'
    p = start(fake, version='6.10.0.14373')
    for name in (str(p.pid), '1'):
        (folder / name / '1').mkdir(parents=True)
        (folder / name / '1' / 'a.tsz').write_bytes(b'')
    if fake == 'ok':
        wait(p)
        p.stop()
    else:
        with pytest.raises(SourceStartError):
            wait(p)
    assert [f.name for f in folder.iterdir()] == ['1']


@windows_only
def test_awkward_project_path(tmp_path, start):
    folder = tmp_path / 'Модель & 100% é'
    folder.mkdir()
    project = folder / 'Example.rsproj'
    project.write_bytes(b'')
    wait(start(project=project))
    assert arguments(tmp_path)[-1] == str(project)


@windows_only
def test_nothing_is_left_when_it_cannot_be_tied_to_this_program(monkeypatch, start):
    pids = []

    def fail(process):
        pids.append(process.pid)
        raise OSError('not allowed')
    monkeypatch.setattr(source_process, '_tie_to_this_program', fail)
    with pytest.raises(OSError, match='not allowed'):
        start('slow')
    assert not psutil.pid_exists(pids[0])


@pytest.mark.parametrize('name, names, position, expected', [
    (None, ['A'], None, None), ('Dry', ['Wet', 'Dry'], None, 'Dry'), ('2010', ['A', '2010'], None, '2'),
    ('Dry', ['Dry', 'Dry'], 1, '2'), ('Dry', ['Wet', 'Dry'], 1, 'Dry'), ('+5', ['A', '+5'], None, '2'),
    (' 12 ', [' 12 '], None, '1'), ('-Dry', ['-Dry'], None, '1'), ('', ['A', ''], None, '2')])
def test_scenario_argument(name, names, position, expected):
    assert scenario_argument(name, names, position) == expected


@pytest.mark.parametrize('name, names, position', [
    ('Dry', ['Dry', 'Dry'], None), ('Wet', ['Dry'], None), ('Dry', [], None), ('Dry', ['Dry', 'Wet'], 1),
    (None, ['Dry', 'Wet'], 1), ('Dry', ['Dry'], 5), ('Dry', ['Wet', 'Dry'], -1)])
def test_scenario_argument_refuses_a_guess(name, names, position):
    with pytest.raises(UnknownScenario):
        scenario_argument(name, names, position)
