from subprocess import Popen, PIPE, TimeoutExpired
import psutil
from psutil import Process
from queue import Queue, Empty  # python 3.x
from threading  import Thread
import sys
from time import sleep, time as _now
from glob import glob
import atexit
import json
import os
import re
import tempfile
import shutil
import threading
from .general import Veneer
from ._proxy import AttributeChainProxy
from pathlib import Path
import logging
logger = logging.getLogger(__name__)

# Non blocking IO solution from http://stackoverflow.com/a/4896288
ON_POSIX = 'posix' in sys.builtin_module_names

# bufsize=1 (line buffering) only applies to text-mode streams; on binary pipes (no
# encoding/text=True here, since stdout/stderr are read as bytes) Python raises
# RuntimeWarning and silently substitutes the default buffer size anyway. 0
# (unbuffered) is honoured for binary pipes without a warning, and is fine here since
# every reader already consumes these pipes with its own readline()/read() loop.
_POPEN_BUFSIZE = 0

# The real Popen class, for isinstance checks: tests replace the module-level Popen with a
# factory function.
_RealPopen = Popen

# How long kill_all_now() waits for killed processes to exit before giving up on them.
_KILL_WAIT_SECS = 10.0

VENEER_EXE_FN='FlowMatters.Source.VeneerCmd.exe'
MANY_VENEERS='D:\\src\\projects\\Veneer\\Compiled'
VENEER_EXE='D:\\src\\projects\\Veneer\\Output\\FlowMatters.Source.VeneerCmd.exe'
IGNORE_LOGS=[
    'log4net:ERROR Failed to find configuration section'
]

# Kestrel's authoritative "bound" message (Source 6+/.NET 8). Reflects the actual port after any
# increment from port-in-use collisions.
_KESTREL_BOUND_RE = re.compile(r'Now listening on:\s*http://[^:/\s]+:(\d+)')
# Veneer's own port announcement. Legacy format used a space separator (" port N"); Source 6 uses
# "http port:N" (colon). The latter can reflect the REQUESTED port for the first instance on a
# taken port and is then superseded by a second emission with the actual port. Treat as a hint
# only; the Kestrel message is authoritative when present.
_VENEER_BOUND_RE = re.compile(r'Started Source RESTful Service on (?:http )?port[ :]\s*(\d+)')


def _is_startup_failure(line):
    """True for a VeneerCmd output line after which the instance will never serve.

    Veneer logs 'COULD NOT START VENEER' (or '... ON PORT N') when its web host fails to
    open, but VeneerCmd keeps running, so the line itself is the only signal. Veneer's log
    lines carry a '[time]' prefix, so that one is matched anywhere in the line.
    """
    return (line.startswith('Cannot find project') or line.startswith('Unhandled exception')
            or 'COULD NOT START VENEER' in line)


class VeneerStartupTimeout(RuntimeError):
    """An instance announced a port but never answered GET /ready within the timeout."""

    def __init__(self, timeout, captured_lines):
        tail = '\n'.join(captured_lines[-40:])
        super().__init__(f'Veneer did not become ready within {timeout:.0f} s. Last output:\n{tail}')
        self.timeout = timeout
        self.captured_lines = list(captured_lines)


def interpret_readiness(ready_status, ready_body, root_status=None, root_body=None):
    """Decide readiness from the probe responses. Pure, so it can be tested without a server.

    - GET /ready -> 200 means ready (protocol >= 20261001).
    - GET /ready -> 503 means a server that implements the endpoint says not ready yet; no
      fallback needed, it's an authoritative answer.
    - Anything else -- 404 (plain missing-route), 405 (confirmed live against a real
      production 6.1 build: CoreWCF's routing rejects GET /ready with Method Not Allowed
      rather than 404 when the route isn't registered, not the 404 originally assumed here
      from reading Program.cs alone) or a connection error (ready_status=None) -- means
      /ready itself told us nothing usable: fall back to whether GET / reports a Scenario.
    """
    if ready_status == 200:
        return True
    if ready_status == 503:
        return False
    if root_status == 200:
        return bool((root_body or {}).get('Scenario'))
    return False


def _probe_ready(port, expected_pid=None, host='localhost', timeout=2.0, port_announced=False):
    """Ask the instance whether it is ready.

    When `expected_pid` is given, GET / must report that PID: it guards against declaring an
    instance ready because some *other* Veneer already answers on the port we expected.

    Servers that predate the PID field (eg protocol 20180501) can't be checked that way. For
    them the port is trusted only when the instance has itself announced it
    (`port_announced`); otherwise a still-loading instance probing the port it requested would
    be answered by whichever instance already holds that port.
    """
    import requests
    base = f'http://{host}:{port}'
    try:
        if expected_pid is not None:
            root = requests.get(f'{base}/', timeout=timeout)
            if not root.ok:
                return False
            reported_pid = root.json().get('PID')
            if reported_pid is None:
                if not port_announced:
                    return False
            elif reported_pid != expected_pid:
                return False
        r = requests.get(f'{base}/ready', timeout=timeout)
        body = r.json() if r.headers.get('content-type', '').startswith('application/json') else None
        if r.status_code in (200, 503):
            return interpret_readiness(r.status_code, body)
        root = requests.get(f'{base}/', timeout=timeout)
        return interpret_readiness(r.status_code, body, root.status_code,
                                   root.json() if root.ok else None)
    except (requests.RequestException, ValueError):
        return False


def _dirname(path):
    return os.path.dirname(str(path))

def _basename(path):
    return os.path.basename(str(path))

def _get_version_number (filename):
    from win32api import GetFileVersionInfo, LOWORD, HIWORD
    try:
        info = GetFileVersionInfo (str(filename), "\\")
        ms = info['FileVersionMS']
        ls = info['FileVersionLS']
        return HIWORD (ms), LOWORD (ms), HIWORD (ls), LOWORD (ls)
    except:
        return 0,0,0,0

def ignore_log(line:str):
    for ignore in IGNORE_LOGS:
        if ignore in line:
            return True
    return False

def kill_all_on_exit(processes):
    # Known follow-up: a bare p.kill() loop, so the first failure stops it and process
    # trees are not killed. start()'s failure path registers _kill_started instead.
    def end_processes():
        for p in processes:
            p.kill()
    atexit.register(end_processes)

def _decode_line(line):
    """Decode one line of VeneerCmd output. Lenient: a console line in another code page,
    or a non-ASCII path echoed back, must not fail startup."""
    return line.decode('utf-8', errors='replace')

def _kill_tree_nowait(p):
    """Kill p and, on Windows, every process below it, children first: with
    start_new_session=True on Windows, start()'s Popen is a cmd.exe wrapper around
    VeneerCmd, and a detached launcher (python -m veneer.detached_start) is the parent of
    the instances it started. Returns the descendants found, so the caller can wait for
    them. Never raises for a process that has already exited.

    Descendants are looked up only for real processes (Popen or psutil.Process) that are
    still running: anything else just gets p.kill()."""
    descendants = []
    if sys.platform == 'win32' and isinstance(p, (_RealPopen, Process)):
        try:
            running = p.poll() is None if isinstance(p, _RealPopen) else p.is_running()
            if running:
                descendants = Process(p.pid).children(recursive=True)
        except psutil.Error:
            logger.debug('Could not list the processes below %s', p.pid, exc_info=True)
            descendants = []
    for d in descendants:
        try:
            d.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error:
            logger.debug('Could not kill %s (below %s)', d.pid, p.pid, exc_info=True)
    try:
        p.kill()
    except (psutil.NoSuchProcess, ProcessLookupError):
        pass
    except OSError:
        # Windows refuses to terminate a process that has just exited; only re-raise if
        # it is in fact still running.
        if isinstance(p, _RealPopen) and p.poll() is None:
            raise
    return descendants

def kill_all_now(processes, timeout=_KILL_WAIT_SECS):
    """Kill each process (a Popen, psutil.Process or PID) and, on Windows, its process
    tree, then wait up to `timeout` seconds in total for them to exit.

    With the default timeout this returns, logging a warning, if a process has still not
    exited by then: it no longer guarantees that every process has exited. timeout=None
    waits as long as it takes, as kill_all_now did before it had a timeout.

    Every kill is sent before anything is waited on, and an error (even a
    KeyboardInterrupt) killing one process does not spare the rest: the first error is
    raised once every kill has been sent and waited on. A KeyboardInterrupt while waiting
    stops the wait and propagates at once; every kill has been sent by then."""
    if isinstance(processes, (int, _RealPopen, Process)):
        processes = [processes]

    killed = []
    first_error = None
    for p in processes:
        try:
            if isinstance(p, int):
                try:
                    p = Process(p)
                except psutil.NoSuchProcess:
                    continue
            killed.append((p, _kill_tree_nowait(p)))
        except BaseException as e:
            if first_error is None:
                first_error = e

    deadline = None if timeout is None else _now() + timeout
    def remaining():
        return None if deadline is None else max(0.0, deadline - _now())

    for p, descendants in killed:
        try:
            try:
                p.wait(timeout=remaining())
            except (TimeoutExpired, psutil.TimeoutExpired):
                logger.warning('Process %s did not exit within %g s of being killed',
                               getattr(p, 'pid', p), timeout)
            except (psutil.NoSuchProcess, ChildProcessError):
                pass
            if descendants:
                _, alive = psutil.wait_procs(descendants, timeout=remaining())
                for d in alive:
                    logger.warning('Process %s (below %s) did not exit within %g s of being killed',
                                   d.pid, getattr(p, 'pid', p), timeout)
        except Exception as e:
            if first_error is None:
                first_error = e
    if first_error is not None:
        raise first_error

def _kill_started(processes):
    """Kill every process start() has started so far. Called while another exception is
    propagating, which is the one the caller must see, so this does not raise: anything
    kill_all_now raises, KeyboardInterrupt included, is logged instead. Returns True if
    every kill went through, False if not (the caller then leaves an at-exit kill
    registered as a fallback)."""
    try:
        kill_all_now(processes)
        return True
    except BaseException:
        logger.warning('Could not kill every Veneer instance started', exc_info=True)
        return False

def kill_every_running_instance_of_veneer_cmd_line():
    import psutil
    for pid in psutil.pids():
        proc = psutil.Process(pid)
        try:
            cmd = proc.cmdline()
        except:
            continue
        if len(cmd) and 'FlowMatters.Source.VeneerCmd.exe' in proc.cmdline()[0]:
            print(f'Killing {pid}')
            proc.kill()

def _enqueue_output(out, queue, tee_path=None):
    tee = open(tee_path, 'a', buffering=1, encoding='utf-8', errors='replace') if tee_path else None
    tee_failed = False
    try:
        for line in iter(out.readline, b''):
            queue.put(line)
            if tee is not None and not tee_failed:
                try:
                    decoded = line.decode('utf-8', errors='replace') if isinstance(line, bytes) else line
                    tee.write(decoded)
                except OSError:
                    # Disk-full, permission revoked, etc. Log once and stop teeing
                    # rather than letting the daemon thread die (which would silently
                    # stop draining stdout/stderr and cause the worker to block).
                    logger.warning('Tee write failed for %s; disabling file capture for this stream',
                                  tee_path, exc_info=True)
                    tee_failed = True
        out.close()
    finally:
        if tee is not None:
            try: tee.close()
            except Exception: pass

def find_veneer_cmd_line_exe(project_fn=None,source_version=None):
    if project_fn:
        project_dir = _dirname(project_fn)
        print('Looking for source_version.txt in %s'%project_dir)
        ver_file = Path(project_dir)/'source_version.txt'
        if ver_file.exists():
            version = open(ver_file).read().split('\n')[0]
            print('Trying to interpret source version=%s'%version)
            if Path(version).exists(): # Actual path to Source...
                direct_path = Path(version)/VENEER_EXE_FN
                print('Trying to go directly to %s'%direct_path)
                if direct_path.exists():
                    return direct_path

            version_in_many = Path(MANY_VENEERS).glob('*'+version+'*')
            if len(version_in_many):
                path_in_many = Path(version_in_many[0])/VENEER_EXE_FN
                print('Trying for %s'%path_in_many)
                if path_in_many.exists():
                    return path_in_many
    return VENEER_EXE

def create_command_line(veneer_path,source_version=None,
                        source_path='C:\\Program Files\\eWater',
                        dest=None,
                        force=True,
                        init_db=False):
    '''
    Copy all Veneer related files and all files from the relevant Source distribution to a third directory,
    for use as the veneer command line.

    veneer_path: Directory containing the Veneer files

    source_version: Version of Source to locate within source_path (e.g. "4.1.1"). If None (default),
                    source_path is treated as the Source build directory directly.

    source_path: Base installation directory for eWater Source, or (when source_version is None) the
                 Source build directory itself.

    dest: Destination to copy Source and Veneer to. If not provided, a temporary directory will be created.

    force: (default True) copy all files even if the directory already exists

    init_db: (default False) if True AND if the command line was created, start an instance in order to
             initialise the database, then terminate.

    Returns: Full path to FlowMatters.Source.VeneerCmd.exe for use with start()

    Note: It is your responsibility to delete the copy of Source and Veneer from the destination directory
    when you are finished with it! (Even if a temporary directory is used!)

    Copy order: Veneer is copied first, then Source. Where files collide (commonly Microsoft/framework
    DLLs), Source's versions win — this is required for Source 6 / .NET 8 builds where Veneer and Source
    each ship their own copies of overlapping dependencies and only Source's versions are compatible.
    '''

    if dest: dest = Path(dest)
    if dest:
        exe_path = dest/'FlowMatters.Source.VeneerCmd.exe'

    if dest and exe_path.exists() and not force:
        return exe_path

    if dest is None:
        dest = Path(tempfile.mkdtemp(suffix='_veneer'))

    if not dest.exists():
        dest.mkdir(parents=True)

    if source_version:
        available = [str(p) for p in Path(source_path).glob('Source *')]
        versions = [_basename(ver).split(' ')[1] for ver in available]
        chosen_one = [ver for ver in versions if ver.startswith(source_version)][-1]
        chosen_one_full = [product_ver for product_ver in available if chosen_one in product_ver][0]
        source_dir = Path(source_path)/chosen_one_full
    else:
        source_dir = Path(source_path)

    source_files = list(source_dir.glob('*.*'))
    if not len(source_files):
        raise Exception('Source files not found at %s'%source_dir)

    veneer_path = Path(veneer_path)
    veneer_files = list(veneer_path.glob('*.*'))
    if not len(veneer_files):
        raise Exception('Veneer files not found at %s'%veneer_path)

    def _copy_tree(src_root, dst_root):
        for child in src_root.iterdir():
            if child.is_file():
                shutil.copyfile(str(child), str(dst_root/child.name))
            elif child.is_dir():
                shutil.copytree(str(child), str(dst_root/child.name), dirs_exist_ok=True)

    # Copy Veneer first, then Source — Source wins on overlapping Microsoft/framework DLLs.
    if veneer_path != dest:
        _copy_tree(veneer_path, dest)
    _copy_tree(source_dir, dest)

    exe_path = Path(dest)/'FlowMatters.Source.VeneerCmd.exe'
    assert exe_path.exists()

    if init_db:
        _proc,_ = start(project_fn=None,n_instances=1,debug=False,veneer_exe=exe_path,ports=9878,return_log_paths=False)
        kill_all_now(_proc)

    return exe_path

CMD_LINE_STAMP_FN = 'veneer_cmdline_stamp.json'
VENEER_PLUGIN_DLL = 'flowmatters.source.veneer.dll'  # compared against a lower-cased basename

# On Windows, a freshly created temp file can be transiently held open by an
# antivirus or search-indexer filter driver scanning it, which makes
# os.replace() fail with PermissionError (WinError 5, Access is denied) even
# though no handle in this process is open on either path - confirmed by
# instrumenting a failure during veneer.sandbox's registry writes and finding
# our own process held nothing on either file at that moment (roughly 5% of
# full-suite runs hit it before this retry existed). It is an external,
# momentary condition, not a resource leak, and it clears within
# milliseconds. A short bounded retry is the correct mitigation here; do not
# delete it as superstition, and do not widen it into an unbounded loop that
# could mask a genuine persistent failure (e.g. the destination locked open
# by another process for real).
#
# Shared by command_line_for()'s build-stamp cache below and
# veneer.sandbox.SandboxRegistry's registry file - two small JSON caches on
# the same machine, hit by the same failure mode.
_REPLACE_RETRIES = 5
_REPLACE_BACKOFF = 0.01     # seconds; multiplied by attempt number


def _replace_with_retry(src, dst):
    for attempt in range(1, _REPLACE_RETRIES + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_RETRIES:
                raise
            sleep(_REPLACE_BACKOFF * attempt)


def write_json_atomic(path, data, tmp_dir=None):
    '''
    Write `data` as JSON to `path` atomically.

    Writes to a temp file (in tmp_dir, defaulting to path's own directory -
    created first if it doesn't exist) and replaces `path` with it via
    _replace_with_retry() above, so a transient AV/indexer PermissionError on
    the rename does not lose data that was otherwise ready to land. On any
    failure the temp file is removed and the exception propagates; `path`
    itself is left untouched either way.
    '''
    directory = tmp_dir if tmp_dir is not None else (os.path.dirname(path) or '.')
    if not os.path.exists(directory):
        os.makedirs(directory)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=directory, suffix='.tmp')
    try:
        with os.fdopen(tmp_fd, 'w') as fp:
            json.dump(data, fp, indent=2)
        _replace_with_retry(tmp_path, path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def command_line_for(v, cache_dir, force=False):
    '''
    Build (or reuse) a Veneer command line matching the Source instance behind client v.

    Derives the Source build directory and the Veneer plugin directory from the
    instance's own status (the `/` endpoint), so no Source version string is guessed
    and the command line cannot disagree with the Source actually running.

    The cache is keyed on SourceVersion, HostExe, veneer_path, and the mtime/size of
    the Veneer plugin DLL itself — so a Source restart against an unchanged install
    reuses the cached build, but an in-place rebuild of the Veneer plugin DLL (as
    happens during veneer-py development) is detected and triggers a rebuild even
    though the paths and SourceVersion are unchanged. Pass force=True to always rebuild
    regardless of the cache.

    v: a Veneer client connected to a running instance.
    cache_dir: directory to build into and reuse. Building copies the whole Source
               distribution, so this should be stable across sessions.
    force: rebuild even if a matching cached build exists.

    Returns: full path to FlowMatters.Source.VeneerCmd.exe

    See also: veneer.sandbox.SandboxRegistry.create(), which takes the returned
    path as its veneer_exe argument.
    '''
    status = v.status()
    source_path = _dirname(status['HostExe'])

    plugins = status.get('PluginsLoaded') or []
    veneer_dlls = [p for p in plugins
                   if _basename(p).lower() == VENEER_PLUGIN_DLL]
    if not veneer_dlls:
        raise Exception(
            'Veneer plugin (%s) not found in PluginsLoaded (%s). Cannot locate the '
            'Veneer files needed to build a command line.' % (VENEER_PLUGIN_DLL, plugins))
    veneer_dll = veneer_dlls[0]
    veneer_path = _dirname(veneer_dll)

    try:
        veneer_dll_mtime = os.path.getmtime(veneer_dll)
        veneer_dll_size = os.path.getsize(veneer_dll)
    except OSError:
        veneer_dll_mtime = None
        veneer_dll_size = None

    stamp = {'SourceVersion': status.get('SourceVersion'),
             'HostExe': status['HostExe'],
             'veneer_path': veneer_path,
             'veneer_dll_mtime': veneer_dll_mtime,
             'veneer_dll_size': veneer_dll_size}

    stamp_path = os.path.join(cache_dir, CMD_LINE_STAMP_FN)
    exe_path = os.path.join(cache_dir, VENEER_EXE_FN)

    if not force and os.path.exists(stamp_path) and os.path.exists(exe_path):
        try:
            with open(stamp_path) as f:
                cached_stamp = json.load(f)
            if cached_stamp == stamp:
                return exe_path
        except (ValueError, OSError):
            pass  # unreadable stamp: fall through and rebuild

    result = create_command_line(veneer_path, source_version=None,
                                 source_path=source_path, dest=cache_dir,
                                 force=True)
    # Atomic + retrying: this write follows the ~1144-file rebuild above, so a
    # transient PermissionError here must not both raise AND throw away a
    # build that just succeeded (see write_json_atomic's docstring).
    write_json_atomic(stamp_path, stamp)
    return str(result)

def clean_up_cmd_line_exe(path=None):
    if path is None:
        pass

    shutil.rmtree(path)

def configure_non_blocking_io(processes, stream, tee_paths=None):
    queues = [Queue() for _ in processes]
    if tee_paths is None:
        tee_paths = [None] * len(processes)
    threads = [
        Thread(target=_enqueue_output, args=(getattr(p, stream), q, tp))
        for p, q, tp in zip(processes, queues, tee_paths)
    ]
    for t in threads:
        t.daemon = True
        t.start()
    return queues, threads

def _find_plugins_file(project_path):
    project_path = Path(project_path)
    if not project_path.is_dir():
        project_path = _dirname(project_path)

    plugin_fn = Path(project_path)/'Plugins.xml'
    if plugin_fn.exists():
        return plugin_fn

    parent = (Path(project_path).parent).absolute()
    if parent==Path(project_path):
        raise Exception('Could not find Plugins.xml in current or ancestor directories')

    return _find_plugins_file(parent)

def overwrite_plugin_configuration(source_binaries,project_fn=None,plugin_fn=None):
    source_binaries = Path(source_binaries)
    if plugin_fn is None:
        project_fn = Path(project_fn)
        plugin_fn = _find_plugins_file(project_fn)
    if not plugin_fn:
        # logger.warn('Unable to overwrite plugins. No Plugin.xml found')
        return
    print(plugin_fn)

    if source_binaries.is_file():
        source_binaries = Path(_dirname(source_binaries))
    source_binaries = source_binaries/'RiverSystem.Forms.exe'

    source_version = '.'.join([str(v) for v in _get_version_number(source_binaries)[00:-1]])
    print(source_version)

    plugin_dir = Path('C:')/'Users'/os.environ['USERNAME']/'AppData'/'Roaming'/'Source'/source_version
    print(plugin_dir)
    if not plugin_dir.exists():
        plugin_dir.mkdir(parents=True)
    plugin_dest_file = Path(plugin_dir)/'Plugins.xml'
    shutil.copyfile(str(plugin_fn),str(plugin_dest_file))
    assert plugin_dest_file.exists()

def _format_startup_failure(n_instances, failed, ports, cmd_lines, processes,
                            captured_stdout, captured_stderr, tail_lines=40):
    """Build a descriptive exception message for one or more failed Veneer
    instances, including the captured stdout/stderr tail so that callers see
    the actual underlying error (e.g. missing rsproj, port already in use,
    missing plugin) rather than a generic 'failed to start'."""
    msg_lines = ['One or more instances of Veneer failed to start.']
    # An instance that exited without printing anything leaves its exit code as the only
    # clue, so lift that into the headline rather than leave it buried below.
    silent_exits = ['instance %d exited with code %s' % (i, processes[i].poll())
                    for i in range(n_instances)
                    if failed[i] and processes[i].poll() is not None
                    and not captured_stdout[i] and not captured_stderr[i]]
    if silent_exits:
        msg_lines[0] = ('One or more instances of Veneer failed to start: %s, '
                        'with no output.' % '; '.join(silent_exits))
    for i in range(n_instances):
        if not failed[i]:
            continue
        msg_lines.append('')
        msg_lines.append('  Instance %d (requested port %d):' % (i, ports[i]))
        msg_lines.append('    command: %s' % cmd_lines[i])
        exit_code = processes[i].poll()
        if exit_code is not None:
            msg_lines.append('    exit code: %s' % exit_code)
        else:
            msg_lines.append('    exit code: (still running when failure detected)')

        stderr_tail = [ln.rstrip('\r\n') for ln in captured_stderr[i][-tail_lines:]]
        stdout_tail = [ln.rstrip('\r\n') for ln in captured_stdout[i][-tail_lines:]]
        if stderr_tail:
            msg_lines.append('    stderr (last %d lines):' % len(stderr_tail))
            msg_lines.extend('      ' + ln for ln in stderr_tail)
        if stdout_tail:
            msg_lines.append('    stdout (last %d lines):' % len(stdout_tail))
            msg_lines.extend('      ' + ln for ln in stdout_tail)
        if not stderr_tail and not stdout_tail:
            msg_lines.append('    (no output captured before exit)')
    return '\n'.join(msg_lines)


_RETURN_LOG_PATHS_UNSET = object()  # sentinel so we can detect omission vs explicit False


def copy_project_files(project_file, extras, dest):
    """Copy project_file and each extra into dest (an existing directory).

    project_file: path to the project file (e.g. .rsproj). Its basename is
                  written directly into dest.
    extras: iterable of paths, each resolved relative to the project file's
            directory and copied into dest preserving that relative path.
            Directories are copied recursively.
    dest: an existing destination directory.

    Returns the full path to the copied project file inside dest.
    """
    assert os.path.exists(project_file)
    dest_fn = os.path.join(dest, os.path.basename(project_file))
    shutil.copyfile(project_file, dest_fn)
    src_dir = os.path.dirname(project_file)
    for e in extras:
        source = os.path.abspath(os.path.join(src_dir, e))
        assert os.path.exists(source)
        target = os.path.abspath(os.path.join(dest, e))
        if os.path.isdir(source):
            shutil.copytree(source, target)
        else:
            shutil.copyfile(source, target)
    return dest_fn


_CLEANUP_POLICIES = ('always', 'never', 'on_clean')


def _normalise_cleanup(cleanup):
    if cleanup is True:
        return 'always'
    if cleanup is False:
        return 'never'
    if cleanup in _CLEANUP_POLICIES:
        return cleanup
    raise ValueError(
        "cleanup must be one of 'always', 'never', 'on_clean' (or True/False); "
        "got %r" % (cleanup,)
    )


# Threshold for physical RAM per instance (total RAM / (n_instances + 1); the "+1" leaves
# headroom for the host process and everything else sharing the machine). Server GC gives
# each instance its own large set of heaps/threads -- fast, but memory-hungry (~8.2 GB RSS,
# measured) and the wrong call once several instances have to share a host's RAM; workstation
# GC is far leaner but slower. 16 GB/instance is the dividing line for now.
_GC_RAM_HEADROOM_THRESHOLD_BYTES = 16 * 1024 ** 3


def _logical_cpu_count():
    """The number of CPUs this process can actually use right now -- os.sched_getaffinity(0)
    (Linux only) where available, since it respects a taskset/cgroup restriction a plain
    os.cpu_count() can't see; falls back to os.cpu_count() everywhere else (e.g. Windows).
    Used both as the per-instance heap count (.NET Server GC gives each instance one heap
    per logical CPU by default) and as the CPU budget those heaps are checked against."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def _default_gc_env_vars(n_instances):
    """gc=None's policy: DOTNET_gcServer=1 (server GC) only when BOTH hold --
      - n_instances * heaps <= logical CPUs (heaps = _logical_cpu_count()), and
      - physical RAM / (n_instances + 1) >= _GC_RAM_HEADROOM_THRESHOLD_BYTES --
    DOTNET_gcServer=0 (workstation GC) otherwise. Always set explicitly, in both directions,
    rather than left to whatever the VeneerCmd build itself defaults to -- that default has
    moved before (server GC for Veneer builds between 2026-08-12 and a later revert,
    workstation before and after), so explicit beats inherited.

    The CPU check is new (2026-10-13): Server GC gives each instance its own heap per
    logical CPU by default, so n_instances >= 2 already oversubscribes the host's cores
    before RAM even enters it -- found the hard way on a 112-core Fedora host, where
    n_instances=1 means 112 heaps competing for 112 cores (fine) but n_instances>=2 means
    well over 112 heaps doing the same (not fine): Server GC's own threads livelocked,
    burning all their CPU contending with each other rather than running the model.
    Workstation GC had no hangs at the same N, ran about 2x the throughput and used about
    half the memory -- the same oversubscription mechanism as the earlier WSL2 N=50 stall.

    Written as the general n_instances * heaps <= logical CPUs formula, not a hard-coded
    n_instances == 1 special case, in case a future caller ever wants heaps to mean
    something other than the full logical-CPU count -- but under this default policy heaps
    IS that same count, so the formula only ever holds for n_instances == 1 in practice:
    the default policy now sets server GC only for a single instance, and only when RAM is
    plentiful too; n_instances >= 2 always gets workstation GC, regardless of RAM."""
    import psutil
    physical_ram = psutil.virtual_memory().total
    heaps = _logical_cpu_count()
    cpu_fits = n_instances * heaps <= heaps
    ram_fits = physical_ram / (n_instances + 1) >= _GC_RAM_HEADROOM_THRESHOLD_BYTES
    if cpu_fits and ram_fits:
        return {'DOTNET_gcServer': '1'}
    return {'DOTNET_gcServer': '0'}


# The canonical spelling of every GC env var _gc_env_vars() can itself set. On Windows,
# os.environ folds every variable NAME to upper-case regardless of how it was set
# (confirmed directly; also noted in test_local_provider.py in the sibling veneer-pool
# repo) -- .NET looks these up case-insensitively anyway, so it's not a functional bug,
# but reporting e.g. "DOTNET_GCSERVER=1" in a log line reads as a typo of the name
# everyone actually writes. _existing_gc_env_vars() maps back to these for display.
_KNOWN_GC_ENV_NAMES_BY_UPPER = {
    name.upper(): name for name in (
        'DOTNET_gcServer', 'DOTNET_GCHeapCount', 'DOTNET_GCDynamicAdaptationMode',
        'DOTNET_GCHeapHardLimit', 'DOTNET_gcConcurrent',
    )
}


def _existing_gc_env_vars():
    """DOTNET_GC*/DOTNET_gcServer variables already present in os.environ -- for the GC
    decision log line below, since popen_env's merge replaces same-named keys with
    whatever this call decides, silently, unless something says so."""
    found = {}
    for key, value in os.environ.items():
        if key.upper().startswith('DOTNET_GC'):
            found[_KNOWN_GC_ENV_NAMES_BY_UPPER.get(key.upper(), key)] = value
    return found


def _format_gc_decision_line(gc, n_instances, gc_vars, physical_ram_bytes, existing_gc_env,
                             logical_cpus):
    """Pure (no I/O): builds the one-line GC decision message start() logs via
    logger.info on every call -- see _log_gc_decision for where the real inputs come
    from. gc_vars is _gc_env_vars(gc, n_instances)'s own return value: this function
    does not re-derive the decision, only describes it.

    Both the CPU check (n_instances * logical_cpus heaps against logical_cpus CPUs) and
    the RAM/instance check against the threshold are always shown, even on an explicit
    gc= branch where neither played any part in the decision (gc=None, the default, is
    the only branch where they do) -- the "(gc=..., default/explicit)" tag is what
    disambiguates that, not their absence.
    """
    threshold_gb = _GC_RAM_HEADROOM_THRESHOLD_BYTES / 1024 ** 3
    ram_gb = physical_ram_bytes / 1024 ** 3
    ram_per_instance_gb = physical_ram_bytes / (n_instances + 1) / 1024 ** 3
    ram_cmp = '<' if ram_per_instance_gb < threshold_gb else '≥'
    cpu_cmp = '≤' if n_instances * logical_cpus <= logical_cpus else '>'
    is_default = gc is None
    policy = 'default' if is_default else 'explicit'
    n_word = 'instance' if n_instances == 1 else 'instances'
    heap_word = 'heap' if logical_cpus == 1 else 'heaps'

    outcome = ', '.join(f'{k}={v}' for k, v in gc_vars.items()) if gc_vars else 'none'

    line = (
        f"GC policy (gc={gc!r}, {policy}): {n_instances} {n_word} × {logical_cpus} "
        f"{heap_word} {cpu_cmp} {logical_cpus} CPUs, {ram_gb:.1f} GB RAM "
        f"→ {ram_per_instance_gb:.1f} GB/instance {ram_cmp} {threshold_gb:.0f} GB "
        f"→ {outcome}"
    )
    if existing_gc_env:
        existing_str = ', '.join(f'{k}={v}' for k, v in existing_gc_env.items())
        line += f"; replaces existing {existing_str} from the environment"
    return line


def _log_gc_decision(gc, n_instances, gc_vars):
    """Logs _format_gc_decision_line's output via the module logger (never print: this
    runs inside whatever application embeds veneer-py, and only its own logging config
    decides where a log record ends up). Exactly one call per start(), regardless of
    outcome, so "nothing was applied" is as visible in the log as "server GC was applied".

    The message includes literal U+2192 (->) and U+2265 (>=) characters, by request,
    matching the exact format the log consumer expects. This cannot raise back into
    start(): a standard library logging.Handler's emit() wraps the actual stream write in
    its own try/except and routes any failure (including a console codepage, e.g. Windows
    cp1252, that can't encode either character) to handleError(), which never re-raises --
    verified directly in test_gc_decision_logging.py against a real StreamHandler writing
    to a cp1252-encoded stream, not just argued from reading the stdlib source.
    """
    import psutil
    physical_ram_bytes = psutil.virtual_memory().total
    logical_cpus = _logical_cpu_count()
    existing_gc_env = _existing_gc_env_vars()
    logger.info(_format_gc_decision_line(gc, n_instances, gc_vars, physical_ram_bytes,
                                         existing_gc_env, logical_cpus))


def _gc_env_vars(gc, n_instances=1):
    """Builds the DOTNET_GC* environment variables for a given ``gc`` setting.

    gc=None (the default): see _default_gc_env_vars -- DOTNET_gcServer=1 (server) or
    DOTNET_gcServer=0 (workstation), explicitly, by the RAM/instance AND CPU/heap
    arithmetic (both must favour server GC; either alone can force workstation GC).
    gc=False: pass nothing at all (no DOTNET_GC* variables set; the VeneerCmd build's own
    default applies, whichever that currently is).
    gc='server': DOTNET_gcServer=1. gc='workstation': DOTNET_gcServer=0.
    gc='dynamic': DOTNET_gcServer=1 + DOTNET_GCDynamicAdaptationMode=1 -- DATAS needs server
    GC underneath it to do anything, so this sets both, unconditionally (contrast with
    gc=None, where whether server or workstation wins depends on RAM/instance).
    gc=<int>: DOTNET_gcServer=1 + DOTNET_GCHeapCount=<int> (an explicit heap-count cap,
    e.g. for several instances sharing one host: cpu_count // n_instances).
    gc=<dict>: raw DOTNET_* variables, merged in as given (escape hatch for anything else).

    Any value other than None is an explicit caller choice and always overrides the
    RAM-based default policy.
    """
    if gc is False:
        return {}
    if gc is None:
        return _default_gc_env_vars(n_instances)
    if gc == 'dynamic':
        return {'DOTNET_gcServer': '1', 'DOTNET_GCDynamicAdaptationMode': '1'}
    if gc == 'server':
        return {'DOTNET_gcServer': '1'}
    if gc == 'workstation':
        return {'DOTNET_gcServer': '0'}
    if isinstance(gc, bool):
        raise ValueError("gc=True is not a valid setting; use None for the default policy")
    if isinstance(gc, int):
        return {'DOTNET_gcServer': '1', 'DOTNET_GCHeapCount': str(gc)}
    if isinstance(gc, dict):
        return dict(gc)
    raise ValueError("Unrecognised gc setting: %r" % (gc,))


class IsolatedSource(object):
    """Run a single Veneer instance against an isolated, throwaway copy of a
    Source project.

    Copies project_file (and related_files) into a fresh temporary directory,
    starts one VeneerCmd instance against the copy, and exposes a ready Veneer
    client (``.v``) plus the sandbox path (``.directory``). Intended for
    workloads that must modify on-disk input files without disturbing the
    original model.

    Usable as a context manager (recommended) or inline with an explicit
    ``shutdown()``.

    Attributes set once construction succeeds:
      v            - ready Veneer client
      directory    - the temp copy directory (modify/read files here)
      project_file - the copied project-file path inside ``directory``
      port         - the actual bound port (may differ from requested)
      process      - the VeneerCmd process
      log_path     - captured stdout/stderr log path inside ``directory``
                     (``<directory>/veneer_logs/``), or None when
                     capture_output is False

    capture_output: when True (default), the instance's combined stdout/stderr
    are teed to a per-port log file under ``<directory>/veneer_logs/``, so the
    log survives alongside the sandbox under cleanup='never'/'on_clean' for
    post-mortem inspection. Set False to disable capture (``log_path`` is then
    None).
    """

    def __init__(self, project_file, related_files=None, *, veneer_exe=None,
                 port=9876, tempdir_prefix='source-isolated-',
                 remote=False, script=True, overwrite_plugins=None,
                 additional_plugins=None, custom_endpoints=None, model=None,
                 debug=False, cleanup='always', capture_output=True,
                 trust_env=None, proxies=None,
                 readiness='http', startup_timeout=600.0, exit_on_stdin_eof=True, gc=None):
        self._cleanup = _normalise_cleanup(cleanup)
        self._shutdown = False
        self.directory = None
        self.project_file = None
        self.process = None
        self.port = None
        self.log_path = None
        self.v = None

        self.directory = tempfile.mkdtemp(prefix=tempdir_prefix)
        try:
            self.project_file = copy_project_files(
                project_file, related_files or [], self.directory)
            # Capture VeneerCmd output inside the sandbox so it survives with
            # the temp copy under cleanup='never'/'on_clean'.
            capture_dir = (os.path.join(self.directory, 'veneer_logs')
                           if capture_output else None)
            # Pass the copy as project_fn (not projects=[...]) so that
            # overwrite_plugins actually takes effect; start() then defaults
            # projects to [project_fn] for the single instance.
            processes, ports, log_paths = start(
                project_fn=self.project_file,
                n_instances=1,
                ports=port,
                veneer_exe=veneer_exe,
                remote=remote,
                script=script,
                overwrite_plugins=overwrite_plugins,
                additional_plugins=additional_plugins or [],
                custom_endpoints=custom_endpoints or [],
                model=model,
                debug=debug,
                capture_output_dir=capture_dir,
                return_log_paths=True,
                readiness=readiness,
                startup_timeout=startup_timeout,
                exit_on_stdin_eof=exit_on_stdin_eof,
                gc=gc,
            )
            self.process = processes[0]
            self.port = ports[0]
            self.log_path = log_paths[0]
            self.v = Veneer(self.port, trust_env=trust_env, proxies=proxies)
        except BaseException:
            # Startup failure is "not clean": only the 'always' policy removes
            # the temp dir. The process (if any) is always killed.
            self._teardown(remove=(self._cleanup == 'always'))
            self._shutdown = True
            raise

    def _teardown(self, remove):
        if self.process is not None:
            try:
                kill_all_now(self.process)
            except Exception:
                logger.exception('Error killing Veneer process during teardown')
            self.process = None
        if remove and self.directory is not None and os.path.exists(self.directory):
            try:
                shutil.rmtree(self.directory)
            except Exception:
                logger.exception('Error removing temp directory %s during teardown',
                                 self.directory)

    def shutdown(self, clean=True):
        """Kill the Veneer instance and (per cleanup policy) remove the temp
        copy. Idempotent. ``clean`` indicates whether the surrounding work
        finished without error; it only affects the 'on_clean' policy. Inline
        callers using 'on_clean' must pass clean=False on their error path to
        keep the sandbox (the context-manager form does this automatically)."""
        if self._shutdown:
            return
        self._shutdown = True
        if self._cleanup == 'always':
            remove = True
        elif self._cleanup == 'never':
            remove = False
        else:  # 'on_clean'
            remove = clean
        self._teardown(remove=remove)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.shutdown(clean=(exc_type is None))
        return False


isolated_copy = IsolatedSource


def start(project_fn=None,n_instances=1,ports=9876,debug=False,remote=False,
          script=True, veneer_exe=None,overwrite_plugins=None,return_io=False,
          model=None,start_new_session=False,additional_plugins=[],
          custom_endpoints=[],projects=None,quiet=False,
          progress_callback=None,capture_output_dir=None,
          detached=False,detached_timeout=120.0,leave_open=False,
          return_log_paths=_RETURN_LOG_PATHS_UNSET,
          readiness='http',startup_timeout=600.0,exit_on_stdin_eof=True,gc=None):
    """
    Start one or more copies of the Veneer command line progeram with a given project file

    Parameters:

    - project_fn - Path to a Source project file (.rsproj) to be loaded into all instances

    - n_instances - Number of copies of the Veneer command line to start (default: 1)
                  - Alternatively, specify a list of models (scenarios) to use, one for each instance

    - ports - A single port number, indicating the port number of the first copy of the Veneer command line,
              OR a list of ports, in which case len(ports)==n_instances  (default: 9876)

    - debug - Set to True to echo all output from Veneer Command Line during startup

    - remote - Allow remote connections (requires registration)

    - script - Allow IronPython scripts

    - veneer_exe - Optional (but often required) path to the Veneer Command Line. If not provided,
                   veneer-py will attempt to identify the version of Veneer Command Line to invoke.
                   If there is a source_version.txt file in the same directory as the project file,
                   this text file will be consulted to identify the version of Source.

    - overwrite_plugins - Falsy (default) or True, If truthy, attempt to override the Source plugins using a Plugins.xml file,
                          in the same directory as the project file (or a parent directory).

    - return_io - Return Queues and Threads for asynchronous IO - for reading output of servers (boolean, default: False)

    - model - Specify the model (scenario) to use. Default None (use first scenario). Can specify by scenario name or 1-based index.
            - If a list of models is provided, the length of the list will be used as n_instances

    - additional_plugins - List of plugin files (DLLs) to load

    - projects - List of project files to load. Should be the same length as n_instances

    - quiet - Suppress all output from the servers (default: False)

    - progress_callback - Optional callable invoked at startup milestones with
                     (stage: str, current: int, total: int, message: str).
                     Stages: 'veneer-start'. The callback runs on the calling
                     thread; exceptions raised by the callback are caught and
                     logged but do not interrupt startup.

    - capture_output_dir - Optional directory path. When provided, each VeneerCmd's combined
                     stdout and stderr are teed to a per-port log file
                     ``<capture_output_dir>/veneer_port_<port>.log``. Existing log files are
                     truncated at the start of each call (session-scoped logs). Default None
                     (no file capture).

    - detached - If True, spawn a sibling Python process in a new terminal window to host the Veneer
                 instances, rather than creating them as children of the current process. Useful when
                 the current interpreter is hosted by something that interferes with child-process IO
                 (e.g. the VS Code Jupyter extension). Windows only; raises NotImplementedError
                 elsewhere. Note: when detached=True, return_io is ignored.

    - detached_timeout - Maximum seconds to wait for the detached launcher to become ready
                         (default: 120.0). Only used when detached=True.

    - leave_open - If True (and detached=True), the spawned terminal window is left open when Veneer
                   children are killed, so the user can read final log output. Default False, which
                   lets the terminal close once its children die.

    - return_log_paths - Opt-in flag for the new per-port log_paths element appended to the return
                         tuple. Defaults to False for back-compat; a DeprecationWarning is emitted
                         in that case to flag that the default will flip to True in a future release.
                         Set explicitly (True or False) to silence the warning. Callers that don't
                         care about log paths can pass False indefinitely.

    - readiness - 'http' (default) polls GET /ready once the instance has announced a port (or
                 after a 10 s grace, for servers that suppress the announcement). Falls back to
                 GET / for servers built before this was added (protocol 20261001). 'stdout' keeps
                 the legacy log-parsing-only behaviour.

    - startup_timeout - Maximum seconds to wait for all instances to become ready before raising
                       VeneerStartupTimeout and killing every instance (default 600.0). None
                       disables the timeout (the legacy behaviour: wait forever).
                       Whatever start() raises -- this timeout, a startup failure, any other
                       error or a KeyboardInterrupt -- it first kills every instance it has
                       started (on Windows, with its process tree).

    - exit_on_stdin_eof - If True (default), hold a pipe to each child's stdin and set
                         VENEER_EXIT_ON_STDIN_EOF=1 in its environment, so instances stop when this
                         process dies (its stdin pipe then closes). Servers built before this was
                         added (protocol 20261001) ignore the unknown environment variable.

    - gc - Sets the started instances' .NET GC environment variables. None (default) sets
          DOTNET_gcServer explicitly, in both directions, by TWO checks that must both favour
          server GC: physical RAM / (n_instances + 1) at or above 16 GB
          (_GC_RAM_HEADROOM_THRESHOLD_BYTES), AND n_instances * heaps at or below the host's
          logical CPU count (heaps = one per logical CPU, Server GC's own default) -- set
          explicitly either way rather than left to the VeneerCmd build's own default, which
          has moved before and could again. The CPU check means n_instances >= 2 already
          oversubscribes the host's cores on its own (a 112-core host running 2+ instances
          means well over 112 heaps competing for 112 cores) -- found to livelock Server GC's
          own threads on a 112-core Fedora host, not just slow it down; Workstation GC had no
          hangs at the same N, about 2x the throughput and about half the memory. In practice
          this means the default policy only ever picks server GC for a single instance, and
          only when RAM is plentiful too -- n_instances >= 2 always gets workstation GC now,
          regardless of RAM.
          Results retention on a long-lived instance is a separate, unrelated source of
          memory growth (one instance measured 2 GB -> 10 GB over 22 runs) -- call
          Veneer.drop_all_runs() between runs on instances that are kept running rather than
          recycled.
          False passes no DOTNET_GC* variables at all, unconditionally (the VeneerCmd build's
          own default applies, whichever that currently is). 'server'/'workstation' set
          DOTNET_gcServer=1/0 explicitly. 'dynamic' sets DOTNET_gcServer=1 AND
          DOTNET_GCDynamicAdaptationMode=1 (DATAS, lower memory than plain server GC at some
          speed cost -- it needs server GC underneath it to do anything, so this sets both).
          An int sets DOTNET_gcServer=1 and DOTNET_GCHeapCount to that value -- the escape
          hatch for anyone who wants capped server GC with several instances, bypassing the
          CPU check entirely (it's an explicit choice, not the default policy). A dict passes
          its own DOTNET_* variables raw. Any of these explicit values overrides the
          RAM-and-CPU-based default policy. See _gc_env_vars() for the exact mapping.
          Every call logs its GC decision as one logger.info line (the gc argument and
          whether the default policy applied, the RAM and CPU/heap arithmetic, the outcome,
          and any pre-existing DOTNET_GC*/DOTNET_gcServer variable it replaces), even when nothing
          is applied -- see _format_gc_decision_line() for the exact message.

       returns processes, ports
                — when return_log_paths=False (legacy default; emits DeprecationWarning).
       returns processes, ports, log_paths
                — when return_log_paths=True. log_paths is a list of per-port log file paths (str),
                  or list of None when capture_output_dir is not provided.
       When return_io=True:
          - returns (processes, ports, io_tuple) when return_log_paths=False
          - returns (processes, ports, io_tuple, log_paths) when return_log_paths=True
          io_tuple = ((stdout_queues, stdout_threads), (stderr_queues, stderr_threads))
    """
    if additional_plugins:
        missing = [p for p in additional_plugins if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                'additional_plugins not found: %s' % ', '.join(repr(p) for p in missing)
            )

    if return_log_paths is _RETURN_LOG_PATHS_UNSET:
        import warnings
        warnings.warn(
            'veneer.manage.start() will gain a log_paths element in its return tuple '
            'in a future release; default return_log_paths will flip from False to True. '
            'Pass return_log_paths=True now to receive (processes, ports, log_paths) and '
            'silence this warning, or pass return_log_paths=False to keep the legacy '
            '(processes, ports) shape and silence this warning.',
            DeprecationWarning,
            stacklevel=2,
        )
        return_log_paths = False

    if detached:
        if capture_output_dir is not None:
            logger.warning(
                'capture_output_dir is ignored when detached=True; '
                'VeneerCmd stdout/stderr will not be captured for the detached cluster'
            )
        detached_result = _start_detached(
            start_kwargs=dict(
                project_fn=str(project_fn) if project_fn else None,
                n_instances=n_instances,
                ports=ports if isinstance(ports, int) else list(ports),
                debug=debug,
                remote=remote,
                script=script,
                veneer_exe=str(veneer_exe) if veneer_exe else None,
                overwrite_plugins=overwrite_plugins,
                return_io=False,
                model=model,
                start_new_session=False,
                additional_plugins=list(additional_plugins) if additional_plugins else [],
                custom_endpoints=list(custom_endpoints) if custom_endpoints else [],
                projects=[str(p) for p in projects] if projects else None,
                quiet=quiet,
                readiness=readiness,
                startup_timeout=startup_timeout,
                exit_on_stdin_eof=exit_on_stdin_eof,
                gc=gc,
            ),
            detached_timeout=detached_timeout,
            leave_open=leave_open,
        )
        # _start_detached always returns the 3-tuple shape; strip log_paths if
        # the caller wants legacy 2-tuple.
        det_procs, det_ports, det_log_paths = detached_result
        if return_log_paths:
            return det_procs, det_ports, det_log_paths
        return det_procs, det_ports

    if problem_launcher_warning := _detect_problematic_launcher():
        logger.warning(problem_launcher_warning)

    if not hasattr(ports,'__len__'):
        ports = list(range(ports,ports+n_instances))

    def _emit_progress(stage, current, total, message):
        if progress_callback is None:
            return
        try:
            progress_callback(stage, current, total, message)
        except Exception:
            logger.warning('progress_callback raised', exc_info=True)

    if not veneer_exe:
        veneer_exe = find_veneer_cmd_line_exe(project_fn)

    if projects and len(projects):
        n_instances = len(projects)
        ports = ports[:n_instances]
        projects = [Path(p).absolute() for p in projects]

    if project_fn:
        project_fn = Path(project_fn).absolute()
        if overwrite_plugins:
            overwrite_plugin_configuration(veneer_exe,project_fn)
        if not projects or not len(projects):
            projects = [project_fn] * n_instances

    extras = ''
    if remote: extras += '-r '
    if script: extras += '-s '
    if model is not None:
        if isinstance(model,int) and model <= 0:
            raise Exception('Model index must be 1-based')

        if isinstance(model,list):
            n_instances = len(model)
        else:
            model = [model] * n_instances

        model_args = []
        for m in model:
            m = str(m)
            if ' ' in m:
                m = '"%s"'%m

            model_args.append(' -m %s '%m)
    else:
        model_args = [' '] * n_instances

    if not hasattr(ports,'__len__'):
        ports = list(range(ports,ports+n_instances))

    if len(additional_plugins):
        extras += ' -l '+ quote_if_space(','.join(additional_plugins))

    if len(custom_endpoints):
        extras += ' -c '+ quote_if_space(','.join(custom_endpoints))

    cmd_lines = ['%s -p %d %s %s'%(veneer_exe,port,model,extras) for (port,model) in zip(ports,model_args)]

    if projects and len(projects):
        cmd_lines = ['%s "%s"'%(cmd_line,str(project_fn)) for cmd_line,project_fn in zip(cmd_lines,projects)]
        # extras += ' "%s"'%str(project_fn)

    # cmd_lines = [cmd_line%port for port in ports]
    if debug:
        for cmd in cmd_lines:
            print('Starting %s'%cmd)
    kwargs={}
    if start_new_session:
        if ON_POSIX:
            kwargs['start_new_session']=start_new_session
        else:
            cmd_line = 'start "Veneer server for %s" %s'%(os.path.basename(project_fn),cmd_line)
            kwargs['shell']=True
    log_paths = [None] * n_instances
    if capture_output_dir is not None:
        os.makedirs(capture_output_dir, exist_ok=True)
        log_paths = [
            os.path.join(capture_output_dir, f'veneer_port_{port}.log')
            for port in ports
        ]
        # Truncate at start of each cluster — these are session-scoped logs.
        for p in log_paths:
            try:
                with open(p, 'w'):
                    pass
            except OSError:
                logger.warning('Could not initialise log file %s', p, exc_info=True)

    popen_stdin = PIPE if exit_on_stdin_eof else None
    # Built from scratch, not the exit_on_stdin_eof-only shortcut this replaced: gc's own
    # policy is independent of exit_on_stdin_eof (it can set DOTNET_GCDynamicAdaptationMode
    # regardless of exit_on_stdin_eof's value), so popen_env must reflect both independently.
    env_overrides = {'VENEER_EXIT_ON_STDIN_EOF': '1'} if exit_on_stdin_eof else {}
    gc_vars = _gc_env_vars(gc, n_instances)
    _log_gc_decision(gc, n_instances, gc_vars)
    env_overrides.update(gc_vars)
    popen_env = {**os.environ, **env_overrides} if env_overrides else None
    # Everything from the first Popen on runs inside this try: whatever escapes -- a failed
    # Popen for a later instance, an error from the readiness probe or from parsing output,
    # the startup timeout, a reported startup failure, or a KeyboardInterrupt -- first kills
    # every instance started so far (and, on Windows, its process tree), then propagates
    # unchanged. Nothing is killed on success.
    processes = []
    try:
        for cmd in cmd_lines:
            processes.append(Popen(cmd,stdin=popen_stdin,stdout=PIPE,stderr=PIPE,bufsize=_POPEN_BUFSIZE,
                                   close_fds=ON_POSIX, env=popen_env, **kwargs))
        _emit_progress('veneer-start', 0, n_instances, f'Starting {n_instances} Veneer instances')
        std_out_queues,std_out_threads = configure_non_blocking_io(processes,'stdout', tee_paths=log_paths)
        std_err_queues,std_err_threads = configure_non_blocking_io(processes,'stderr', tee_paths=log_paths)

        ready = [False for p in range(n_instances)]
        failed = [False for p in range(n_instances)]
        # Buffer all stdout/stderr per instance during startup so that, if any instance fails, we
        # can include the actual error output in the exception we raise. Without this, callers
        # (including non-interactive ones whose stdout is captured/redirected) only see the
        # generic "failed to start" message and lose the specific reason — e.g. that the rsproj
        # file does not exist.
        captured_stdout = [[] for _ in range(n_instances)]
        captured_stderr = [[] for _ in range(n_instances)]
        # True once Kestrel has reported the actual bound port for instance i. Prefer this over any
        # earlier hint from Veneer's own "Started Source RESTful Service" line (which can reflect the
        # requested port before a port-in-use increment on Source 6+).
        port_authoritative = [False for p in range(n_instances)]
        # Timestamp of "Server started. Ctrl-C to exit" for instance i. Used to fall back to the
        # Veneer-announced port if Kestrel's authoritative message never arrives (legacy Source).
        server_started_at = [None for p in range(n_instances)]
        # Timestamp of the most recent Veneer port announcement. Some Source builds emit no Kestrel
        # "Now listening on:" line on stdout and no "Server started. Ctrl-C to exit" line either,
        # leaving the Veneer announcement as the only stdout signal. After a grace period with no
        # further announcements (re-announcements supersede earlier ones), accept the latest
        # Veneer-announced port as ready.
        veneer_announced_at = [None for p in range(n_instances)]
        LEGACY_GRACE_SECS = 5.0

        all_ready = False
        any_failed = False
        actual_ports = ports[:]
        started_at = _now()
        last_probe_at = [0.0] * n_instances
        while not (all_ready or any_failed):
            for i in range(n_instances):
                process_exited = processes[i].poll() is not None
                if process_exited:
                    failed[i]=True

                end=False
                while not end:
                    try:
                        line = _decode_line(std_err_queues[i].get_nowait())
                    except Empty:
                        end = True
                        pass
                    else:
                        if not ignore_log(line):
                            captured_stderr[i].append(line)
                            if not quiet:
                                print('ERROR[%d] %s'%(i,line))
                            if _is_startup_failure(line):
                                failed[i] = True

                if ready[i]:
                    continue

                end = False
                while not end:
                    try:
                        line = _decode_line(std_out_queues[i].get_nowait())
                    except Empty:
                        end = True
                        sleep(0.05)
                    else:
                        captured_stdout[i].append(line)
                        kestrel_match = _KESTREL_BOUND_RE.search(line)
                        if kestrel_match:
                            actual_ports[i] = int(kestrel_match.group(1))
                            port_authoritative[i] = True
                        else:
                            veneer_match = _VENEER_BOUND_RE.search(line)
                            if veneer_match and not port_authoritative[i]:
                                actual_ports[i] = int(veneer_match.group(1))
                                veneer_announced_at[i] = _now()

                        if 'Server started. Ctrl-C to exit' in line:
                            if server_started_at[i] is None:
                                server_started_at[i] = _now()
                        elif _is_startup_failure(line):
                            end = True
                            failed[i] = True
                            if not quiet:
                                print('Server %d on port %d failed to start: %s'%(i,ports[i],line.rstrip('\r\n')))
                            sys.stdout.flush()
                        if debug and not line.startswith('Unable to delete'):
                            if not quiet:
                                print("[%d] %s"%(i,line))
                            sys.stdout.flush()

                # Decide readiness per instance after each drain pass.
                # - Kestrel message seen: authoritative port, ready immediately.
                # - Legacy Source (no Kestrel output): after "Server started" plus a short grace,
                #   accept the Veneer-announced port. Without any port signal, fall back to the
                #   requested port — the legacy behaviour prior to this change.
                # - Source builds that emit neither "Now listening on:" nor "Server started":
                #   after a grace with no further Veneer port announcements, treat the latest
                #   announced port as ready.
                if not ready[i] and not failed[i]:
                    if readiness == 'http':
                        # Probe once the server has announced its port, or after it has been alive
                        # for ten seconds (covers -v Warning, which suppresses the announcement).
                        # The PID check inside _probe_ready stops a foreign instance on that port
                        # counting.
                        announced = port_authoritative[i] or veneer_announced_at[i] is not None
                        alive_long_enough = (_now() - started_at) > 10.0
                        due = (_now() - last_probe_at[i]) >= 0.5     # one probe per half second per instance
                        decided = False
                        if (announced or alive_long_enough) and due:
                            last_probe_at[i] = _now()
                            # With start_new_session=True on Windows the child is launched through
                            # cmd.exe (shell=True), so processes[i].pid is not VeneerCmd's; skip the
                            # guard.
                            expected = None if kwargs.get('shell') else processes[i].pid
                            decided = _probe_ready(actual_ports[i], expected_pid=expected,
                                                   port_announced=announced)
                    else:
                        legacy_timeout = (server_started_at[i] is not None
                                          and (_now() - server_started_at[i]) >= LEGACY_GRACE_SECS)
                        veneer_settled = (veneer_announced_at[i] is not None
                                          and (_now() - veneer_announced_at[i]) >= LEGACY_GRACE_SECS)
                        decided = port_authoritative[i] or legacy_timeout or veneer_settled
                    if decided:
                        ready[i] = True
                        ready_count = sum(ready)
                        _emit_progress('veneer-start', ready_count, n_instances,
                                       f'Starting Veneer instances ({ready_count}/{n_instances} ready)')
                        if not quiet:
                            print('Server %d on port %d is ready'%(i,actual_ports[i]))
                        sys.stdout.flush()
            all_ready = len([r for r in ready if not r])==0
            any_failed = len([f for f in failed if f])>0
            if startup_timeout is not None and not all_ready and not any_failed and (_now() - started_at) > startup_timeout:
                # The except below kills every instance.
                raise VeneerStartupTimeout(startup_timeout, [l for lines in captured_stdout for l in lines])

        if any_failed:
            # Give the reader threads a moment to drain any remaining buffered output from
            # processes that have just exited, then pull whatever is left in the queues. This
            # ensures the actual error message (e.g. the line naming the missing rsproj) makes
            # it into the exception even if it arrived after we first noticed the process had
            # exited.
            sleep(0.5)
            for i in range(n_instances):
                while True:
                    try:
                        line = _decode_line(std_err_queues[i].get_nowait())
                    except Empty:
                        break
                    if not ignore_log(line):
                        captured_stderr[i].append(line)
                while True:
                    try:
                        line = _decode_line(std_out_queues[i].get_nowait())
                    except Empty:
                        break
                    captured_stdout[i].append(line)

            # Formatted before the except below kills every instance, so the exit codes it
            # reports are the ones start() saw, not the kill's own.
            raise Exception(_format_startup_failure(
                n_instances, failed, ports, cmd_lines, processes,
                captured_stdout, captured_stderr,
            ))
    except BaseException:
        # The original exception always propagates, even past a second Ctrl-C during the
        # cleanup: every kill is sent before kill_all_now waits, so a second Ctrl-C only
        # cuts that wait short. If any kill failed, _kill_started is registered to run again
        # at exit, as a fallback (it tries every process, with its tree).
        if not _kill_started(processes):
            try:
                atexit.register(_kill_started, processes)
            except Exception:
                logger.warning('Could not register an at-exit kill for the Veneer instances',
                               exc_info=True)
        raise

    kill_all_on_exit(processes)

    io_tuple = ((std_out_queues,std_out_threads),(std_err_queues,std_err_threads))
    if return_io:
        if return_log_paths:
            return processes, actual_ports, io_tuple, log_paths
        return processes, actual_ports, io_tuple
    if return_log_paths:
        return processes, actual_ports, log_paths
    return processes, actual_ports

# How far a reported instance's create_time may differ from the one the launcher recorded.
_CREATE_TIME_TOLERANCE_SECS = 1.0


def _detached_launch_processes(handshake_path, config_path, started_after):
    """The still-running processes a detached launch started:

    - the launcher: any process whose command line names this launch's own config file
      (a fresh temporary path), apart from the cmd.exe window hosting it, and which was
      created since the launch began. Found by searching rather than from the handshake's
      launcher_pid, so a launcher that has not yet written its PID is found too, and a
      stale launcher_pid is never trusted.
    - each Veneer instance the handshake reports, only if its create_time matches the one
      the launcher recorded next to its PID (within _CREATE_TIME_TOLERANCE_SECS), so a PID
      since reused by another process is skipped. A handshake without create times (from
      an older launcher) cannot be verified, so its instances are skipped too; they are
      still killed as part of the launcher's process tree.

    If the handshake cannot be read (Windows can refuse while the launcher is replacing
    it), the launcher found by the search is still returned.
    """
    from .detached_handshake import read_handshake
    config = str(config_path)
    found = {}
    # create_time is by far the slowest attribute to fetch for every process, so it is
    # read only for the few whose command line matches.
    for proc in psutil.process_iter(['cmdline', 'name']):
        info = proc.info
        if (info.get('name') or '').lower() == 'cmd.exe':
            continue
        if not any(config in part for part in (info.get('cmdline') or [])):
            continue
        try:
            if proc.create_time() >= started_after:
                found[proc.pid] = proc
        except psutil.Error:
            pass

    try:
        payload = read_handshake(handshake_path) or {}
        pids = payload.get("veneer_pids") or []
        create_times = payload.get("veneer_create_times") or []
        for i, pid in enumerate(pids):
            expected = create_times[i] if i < len(create_times) else None
            if not isinstance(pid, int) or pid in found or not isinstance(expected, (int, float)):
                continue
            try:
                proc = Process(pid)
                if abs(proc.create_time() - expected) <= _CREATE_TIME_TOLERANCE_SECS:
                    found[pid] = proc
            except psutil.Error:
                pass
    except Exception:
        logger.warning('Could not read the detached launcher handshake at %s; killing only '
                       'the launcher found by its command line', handshake_path, exc_info=True)
    return list(found.values())


def _cancel_detached_launch(config_path):
    """Rename the launch's config file away, so a launcher that has not started yet fails
    reading it before it starts anything. Best effort: Windows refuses while the file is
    open, and a launcher already running no longer needs it."""
    try:
        os.replace(config_path, Path(config_path).with_name('config.cancelled.json'))
    except OSError:
        pass


def _kill_detached_launch(handshake_path, config_path, started_after, _at_exit=False):
    """Cancel a detached launch and kill whatever it started (see
    _detached_launch_processes), each with its process tree. Never raises, KeyboardInterrupt
    included: an exception is already propagating. If the search or any kill fails, this
    registers itself to run again at exit, as start() does."""
    _cancel_detached_launch(config_path)
    try:
        processes = _detached_launch_processes(handshake_path, config_path, started_after)
        all_killed = _kill_started(processes) if processes else True
    except BaseException:
        logger.warning('Could not find or kill the processes the detached launch at %s started',
                       config_path, exc_info=True)
        all_killed = False
    if not all_killed and not _at_exit:
        try:
            atexit.register(_kill_detached_launch, handshake_path, config_path, started_after,
                            True)
        except Exception:
            logger.warning('Could not register an at-exit kill for the detached launch',
                           exc_info=True)


def _start_detached(start_kwargs, detached_timeout, leave_open):
    """Spawn ``veneer.detached_start`` in a new terminal window, wait for it
    to publish actual ports, and return ``(processes, actual_ports)`` in the
    same shape as the in-process ``start()`` path.

    Windows-only for now. On POSIX, raises NotImplementedError.
    """
    import json
    import subprocess
    from psutil import Process as _PsProcess

    from .detached_handshake import (
        HandshakeStatus,
        wait_for_status,
        write_handshake,
    )

    if not sys.platform.startswith("win"):
        raise NotImplementedError(
            "detached=True is currently Windows-only. Open an issue with your "
            "preferred terminal emulator if you need POSIX support."
        )

    work_dir = Path(tempfile.mkdtemp(prefix="veneer_detached_"))
    config_path = work_dir / "config.json"
    handshake_path = work_dir / "handshake.json"

    config_path.write_text(json.dumps({
        "handshake_path": str(handshake_path),
        "start_kwargs": start_kwargs,
    }))

    write_handshake(handshake_path, {
        "status": HandshakeStatus.STARTING,
        "launcher_pid": None,
        "veneer_pids": [],
        "actual_ports": [],
        "error": None,
    })

    # Fix 1: Register work_dir cleanup before the wait so KeyboardInterrupt also triggers it.
    def _cleanup_work_dir():
        shutil.rmtree(work_dir, ignore_errors=True)
    atexit.register(_cleanup_work_dir)

    # Fix 4: Use list2cmdline so paths with spaces are quoted correctly on Windows.
    title = f"Veneer launcher ({start_kwargs.get('n_instances') or 1})"
    inner = subprocess.list2cmdline(
        [sys.executable, "-m", "veneer.detached_start", str(config_path)]
    )
    cmd = f'start "{title}" cmd /k {inner}'
    # From here on, anything that escapes -- the handshake timing out, a KeyboardInterrupt
    # while waiting, or an error once it is ready -- first kills the launcher's process tree
    # (the launcher and every Veneer instance it started) and any instance it reported, then
    # propagates unchanged. The cleanup first renames the config file away, so a launcher
    # that has not started yet (still inside cmd.exe's "start") fails before starting
    # anything; see _detached_launch_processes for how a reused PID is told apart.
    launch_began = _now()
    subprocess.Popen(cmd, shell=True)
    launcher_reported_failure = False
    try:
        try:
            payload = wait_for_status(
                handshake_path,
                {HandshakeStatus.READY, HandshakeStatus.FAILED},
                timeout=detached_timeout,
            )
        except TimeoutError:
            raise TimeoutError(
                f"Detached Veneer launcher did not become ready within "
                f"{detached_timeout}s. Its config and handshake files are in "
                f"{work_dir}."
            )

        if payload["status"] == HandshakeStatus.FAILED:
            # The launcher's own start() raised, and so has already killed the instances
            # it started; the launcher is now exiting by itself, printing why into its
            # window. Leave it to do that.
            launcher_reported_failure = True
            raise RuntimeError(
                f"Detached Veneer launcher failed: {payload.get('error')}"
            )

        processes = [_PsProcess(pid) for pid in payload["veneer_pids"]]
        actual_ports = payload["actual_ports"]

        # Fix 3: Reconstruct a Process for the launcher PID so we can kill it when leave_open=False.
        launcher_proc = _PsProcess(payload["launcher_pid"]) if payload.get("launcher_pid") else None

        # Fix 2: Always register Veneer children for atexit teardown regardless of leave_open.
        kill_all_on_exit(processes)

        # Fix 3: Kill the launcher terminal only when leave_open=False (registered separately so
        # callers that call kill_all_now(processes) directly don't accidentally hit the launcher).
        if not leave_open and launcher_proc is not None:
            kill_all_on_exit([launcher_proc])
    except BaseException:
        if not launcher_reported_failure:
            _kill_detached_launch(handshake_path, config_path, launch_began)
        raise

    # Note: capture_output_dir is not supported for the detached path (Veneer
    # instances run in a separate terminal process whose IO cannot be redirected
    # here). log_paths is therefore always all-None in this path.
    return processes, actual_ports, [None] * len(actual_ports)

def print_from_all(queues,prefix=''):
    for i in range(len(queues)):
        end=False
        while not end:
            try:
                line = _decode_line(queues[i].get_nowait())
            except Empty:
                end = True
                pass
            else:
                print('%s[%d] %s'%(prefix,i,line))

def find_processes(search,ext='.exe'):
    import psutil
    processes = psutil.process_iter()
    def try_name(p):
        try: return p.name()
        except:return None

    if not search.endswith(ext):
        search += ext

    return [p for p in processes if try_name(p)==search]

def find_veneers(search=None):
    veneers = find_processes('FlowMatters.Source.VeneerCmd')

    if search:
        veneers = [v for v in veneers if search in ' '.join(v.cmdline())]
    return veneers

def cleanup_project_temp_dir(dir,background=True):
    dir = Path(dir)
    if not dir.exists():
        return
    
    holding_dir = (Path(dir)/'..'/'veneer-holding-directory-for-removal').absolute()
    
    project_temp_dirs = dir.glob('*')

    for project_temp_dir in project_temp_dirs:
        if not project_temp_dir.is_dir():
            continue
        try:
            potential_pid = int(project_temp_dir.name)
        except:
            continue
        try:
            _process = Process(potential_pid)
            if _process.is_running():
                    print('Process %d is running. Ignoring'%potential_pid)
                    continue
        except:
            pass
        print('Cleaning up %s'%project_temp_dir)
        shutil.move(str(project_temp_dir),str(holding_dir/str(potential_pid)))
    if holding_dir.exists():
        if background:
            print('Cleaning up %s in background.'%holding_dir)
            threading.Thread(target = lambda : shutil.rmtree(str(holding_dir))).start()
        else:
            print('Cleaning up %s.'%holding_dir)
            shutil.rmtree(str(holding_dir))
class BulkVeneer(object):
    def __init__(self, ports=[], clients=[], verbose=False):
        self.veneers = [Veneer(port) for port in ports]
        self.veneers += clients
        self.verbose = verbose

    def call_path(self, client, path, *pargs, **kwargs):
        if self.verbose:
            print('Calling %s on port %d' % ('.'.join(path), client.port))
        target = client
        for p in path:
            target = getattr(target, p)
        return target(*pargs, **kwargs)

    def call_on_all(self, path, *pargs, **kwargs):
        result = [self.call_path(v, path, *pargs, **kwargs) for v in self.veneers]
        result = [r for r in result if r is not None]
        if kwargs.get('run_async'):
            return [r.getresponse().getcode() for r in result]
        if len(result):
            return result
        return None

    def __getattr__(self, attrname):
        if attrname.startswith('_'):
            raise AttributeError(attrname)
        return AttributeChainProxy(self._make_resolver(), (attrname,))

    def _make_resolver(self):
        def resolve(path, args, kwargs):
            return self.call_on_all(list(path), *args, **kwargs)
        return resolve

# +++ Need something to read latest messages from processes...

def quote_if_space(fn:str)->str:
    if (' ' in fn) and (not fn.startswith('"')) and (not fn.endswith('"')):
        return '"%s"'%fn
    return fn

def _detect_problematic_launcher():
    """Return a warning string if the current process chain looks like it may
    spawn child processes without proper interactive window station
    attachment, otherwise None."""
    try:
        import psutil, sys
        if not sys.platform.startswith('win'):
            return None
        names = {p.name().lower() for p in psutil.Process().parents()}
        if 'code.exe' in names:
            return ('Detected VS Code in parent process chain. Launching Veneer '
                    'instances from a VS Code Jupyter notebook is known to cause '
                    'intermittent startup hangs. If you see Veneer instances '
                    'unable to respond to requests, run the same code from Jupyter Lab '
                    'or a plain python file. See veneer-py docs.')
    except Exception:
        pass
    return None
