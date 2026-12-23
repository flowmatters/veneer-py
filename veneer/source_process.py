'''
Start one VeneerCmd to open one project, and watch and stop it. Windows only.

    process = start_source(copy.exe, 'Example.rsproj')
    try:
        process.wait()                  # until the project is open
        v = process.client()
        ...
    finally:
        process.stop()

manage.start is for scripts and notebooks. This is for programs with a window or commands of their
own: start_source returns at once, waiting has no time limit and can be stopped from another
thread, nothing is printed, no console window opens, and VeneerCmd can't outlive the program.

VeneerCmd is started from a folder that holds both it and Source, such as one made by
source_install.make_merged_copy.
'''
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

from . import manage
from .source_install import Stopped, _remove, version_key

_POLL_SECS = 0.2
_OPENING = 'Opening project file'
_TIME = re.compile(r'^\[[^\]]*\d[:.]\d\d[^\]]*\] ?')      # Veneer starts the lines of its log with the time
_STACK_LINE = re.compile(r'\s*at \S')
_UNHANDLED = re.compile(r'Unhandled exception[:.] ')
_WHOLE_NUMBER = re.compile(r'\s*[+-]?\d+\s*$')


class SourceStartError(RuntimeError):
    '''Source or Veneer failed before the project was ready. The message is the reason.'''

    def __init__(self, reason: str, opening: bool, output: List[str]):
        super().__init__(reason)
        self.reason = reason        # from the output. Empty if there was none
        self.opening = opening      # whether it had begun to open the project
        self.output = output


class UnknownScenario(ValueError):
    '''The project has no such scenario, or several with that name and no position was given.'''


def scenario_argument(name: Optional[str], names: Sequence[str], position: Optional[int] = None) -> Optional[str]:
    '''
    What to give VeneerCmd to open the scenario with this name, for start_source. None, for the
    first scenario, if there is no name or position.

    names: the project's scenarios, in order (ProjectInfo.scenarios).
    position: which of them, counting from 0. Needed only if several have the name.

    VeneerCmd takes a whole number as a position, counting from 1, and anything that starts with a
    dash as an option, so scenarios with such names are given by position.
    '''
    if name is None and position is None:
        return None
    positions = [i for i, n in enumerate(names) if n == name]
    if position is not None:
        positions = [i for i in positions if i == position]
    if len(positions) != 1:
        raise UnknownScenario('The project has %s scenario named %s%s' % (
            'more than one' if positions else 'no', name, '' if position is None else ' at position %d' % (position + 1)))
    if names.count(name) > 1 or not name.strip() or name.startswith('-') or _WHOLE_NUMBER.match(name):
        return str(positions[0] + 1)
    return name


def start_source(exe, project, *, scenario=None, plugins=(), version=None) -> 'SourceProcess':
    '''
    Start VeneerCmd, which opens the project, and return without waiting for it.

    exe: VeneerCmd, in a folder that also holds Source.
    scenario: from scenario_argument. The default is the project's first.
    plugins: files to load, besides those registered in Source.
    version: Source's, such as '6.10.0.14373'. Used only to find the temporary files Source leaves.
    '''
    if version is not None:
        version_key(version)        # fails now, not when stopping
    plugins = [os.path.abspath(str(p)) for p in plugins]
    for plugin in plugins:
        if ',' in plugin:
            raise ValueError('A plugin can\'t be loaded from a path with a comma in it: %s' % plugin)
    # VeneerCmd moves to the project's folder before it opens it, so relative paths would fail
    port = _free_port()
    command = _command(os.path.abspath(str(exe))) + ['-p', str(port), '-s']
    if scenario is not None:
        command += ['-m', scenario]
    if plugins:
        command += ['-l', ','.join(plugins)]        # some versions fail if -l is repeated
    command.append(os.path.abspath(str(project)))

    popen = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    job = None
    try:
        job = _tie_to_this_program(popen)
        return SourceProcess(popen, job, port, version)
    except BaseException:
        try:
            manage.kill_all_now([popen])
        finally:
            if job is not None:
                _close_job(job)
            for stream in (popen.stdin, popen.stdout, popen.stderr):
                stream.close()
        raise


class SourceProcess:
    '''One running VeneerCmd. Made by start_source.'''

    def __init__(self, popen, job, port, version):
        self.pid = popen.pid
        self.port = None                # once ready
        self.scenario = None            # the name of the open scenario as Veneer reports it, once ready
        self.stage = 'starting'         # then 'opening' and 'ready'. 'failed' or 'stopped' at the end
        self._popen = popen
        self._job = job
        self._requested_port = port
        self._version = version
        self._lines = []                # (stream, text) in the order they arrived
        self._stopping = threading.Event()
        self._ending = threading.Lock()     # held while stopping, so that every stop waits for it to finish
        self._changing = threading.Lock()   # held to change stage and _ended
        self._ended = False
        self._readers = [threading.Thread(target=manage._enqueue_output, args=(stream, _Lines(self, name)), daemon=True)
                         for name, stream in (('out', popen.stdout), ('err', popen.stderr))]
        for reader in self._readers:
            reader.start()

    @property
    def output(self) -> List[str]:
        '''Every line so far. Lines can hold paths, and names from the project.'''
        return [text for _, text in list(self._lines)]

    def client(self):
        '''A Veneer client for the open project.'''
        from . import Veneer
        return Veneer(port=self.port)

    def wait(self, on_stage=None) -> None:
        '''
        Return when the project is open and Veneer is ready, however long that takes.

        on_stage: called with 'starting', 'opening' and 'ready' as each is reached.

        Raises SourceStartError, having stopped the process, if it fails, and
        source_install.Stopped if stop is called.
        '''
        import requests
        told = []

        def tell(*stages):
            for stage in stages:
                if stage not in told:
                    told.append(stage)
                    if on_stage is not None:
                        on_stage(stage)

        tell('starting')
        with requests.Session() as session:
            session.trust_env = False       # a proxy would never reach this computer's Veneer
            while not self._stopping.is_set():
                if self.stage == 'opening':
                    tell('opening')
                if self._popen.poll() is not None or any(
                        manage._is_startup_failure(text) for text in self.output):
                    if self._stopping.is_set():
                        break
                    raise self._failure()
                scenario = self._ask(session)
                if scenario is not None:
                    with self._changing:
                        if self._stopping.is_set():
                            break
                        # If it has ended, another thread's wait saw it fail. The next turn reports it
                        ready = not self._ended
                        if ready:
                            self.scenario = scenario
                            self.stage = 'ready'
                    if ready:
                        tell('opening', 'ready')
                        return
                self._stopping.wait(_POLL_SECS)
        raise Stopped('Stopped while opening the project')

    def stop(self) -> None:
        '''Stop VeneerCmd and delete its temporary files. Works from any thread, and more than once.'''
        self._stopping.set()
        self._end('stopped')

    def _end(self, stage):
        with self._ending:
            if self._ended:
                return
            try:
                manage.kill_all_now([self._popen])
            finally:
                _close_job(self._job)       # this also kills anything left
                with self._changing:
                    self._ended = True
                    self.stage = stage
                self._clean_up()

    def _clean_up(self):
        for reader in self._readers:
            reader.join(2)
        try:
            self._popen.stdin.close()
        except OSError:
            pass
        local = os.environ.get('LOCALAPPDATA')
        if local and self._version:
            _remove(Path(local) / 'eWater' / 'Source' / ('%d.%d' % version_key(self._version)) / 'TempProjectData'
                    / str(self.pid))

    def _failure(self):
        # The line that shows the failure can arrive before its cause
        deadline = time.monotonic() + 1
        while self._popen.poll() is None and time.monotonic() < deadline:
            self._stopping.wait(0.05)
            if self._stopping.is_set():
                break
        self._end('stopped' if self._stopping.is_set() else 'failed')
        if self.stage == 'stopped':
            return Stopped('Stopped while opening the project')
        return SourceStartError(_reason(list(self._lines)), any(_OPENING in text for text in self.output), self.output)

    def _add_line(self, stream, line):
        text = manage._decode_line(line).rstrip()
        if _OPENING in text:
            with self._changing:
                if self.stage == 'starting':
                    self.stage = 'opening'
        self._lines.append((stream, text))

    def _ask(self, session):
        '''
        The name of the open scenario if this process's Veneer is ready, or None.

        Follows manage._probe_ready: Veneer must report this process's id. One too old to report any is
        trusted only on a port that this process has announced.
        '''
        import requests
        announced = self._announced_port()
        port = announced or self._requested_port
        url = 'http://localhost:%d' % port
        # Without an announcement there is probably nothing there, which takes the whole time to find out
        timeout = 2 if announced else 0.5
        try:
            root = session.get(url + '/', timeout=timeout)
            status = root.json() if root.ok else None
            if not isinstance(status, dict):        # some other program
                return None
            pid = status.get('PID')
            if (pid is None and announced is None) or pid not in (None, self.pid):
                return None
            ready = session.get(url + '/ready', timeout=timeout)
            if not manage.interpret_readiness(ready.status_code, None, root.status_code, status):
                return None
        except (requests.RequestException, ValueError):
            return None
        self.port = port
        return status.get('Scenario') or ''

    def _announced_port(self):
        # As manage.start: the web server's own line is right, and Veneer's last one supersedes the others
        for pattern in (manage._KESTREL_BOUND_RE, manage._VENEER_BOUND_RE):
            ports = [match.group(1) for match in map(pattern.search, self.output) if match]
            if ports:
                return int(ports[-1])
        return None


class _Lines:
    '''Gives one stream's lines to a SourceProcess, as the queue that manage._enqueue_output puts them in.'''

    def __init__(self, process, stream):
        self.process = process
        self.stream = stream

    def put(self, line):
        self.process._add_line(self.stream, line)


def _reason(lines) -> str:
    '''Why VeneerCmd failed, from its output, as (stream, text) in the order the lines arrived.'''
    lines = [(stream, _TIME.sub('', text)) for stream, text in lines]
    lines = [(stream, text) for stream, text in lines if text.strip()]
    texts = [text for _, text in lines]
    for text in texts:
        if text.startswith('You must install'):
            return text
    for i, text in enumerate(texts):
        if text.startswith('COULD NOT START VENEER ON PORT'):
            return ' '.join(texts[max(i - 1, 0):i + 1])
        if text.startswith('COULD NOT START VENEER'):
            return ' '.join(texts[i:i + 2])
    for i, (stream, text) in enumerate(lines):
        match = _UNHANDLED.match(text)
        if match:
            message = [text[match.end():]]
            for other, more in lines[i + 1:]:
                if other == stream:
                    if _STACK_LINE.match(more):
                        break
                    message.append(more.strip())
            return ' '.join(message)
    return next((text for text in reversed(texts) if not _STACK_LINE.match(text)), '')


def _command(exe):
    return [exe]


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _kernel32():
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    api.SetInformationJobObject.restype = wintypes.BOOL
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.AssignProcessToJobObject.restype = wintypes.BOOL
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    return api


def _tie_to_this_program(popen):
    '''
    Put a process in a Windows job that ends it when this program ends, however that happens.
    Returns the job, which must be kept open.
    '''
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
                    ('SchedulingClass', wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [('Basic', BasicLimits), ('IoCounters', ctypes.c_uint64 * 6),
                    ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

    api = _kernel32()
    limits = ExtendedLimits()
    limits.Basic.LimitFlags = 0x2000        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    extended_limit_information = 9
    if not (api.SetInformationJobObject(job, extended_limit_information, ctypes.byref(limits), ctypes.sizeof(limits))
            and api.AssignProcessToJobObject(job, int(popen._handle))):
        error = ctypes.WinError(ctypes.get_last_error())
        try:
            popen.wait(1)       # Windows refuses a process that has already ended. Its output says why it did
            return job
        except subprocess.TimeoutExpired:
            pass
        api.CloseHandle(job)
        raise error
    return job


def _close_job(job):
    _kernel32().CloseHandle(job)
