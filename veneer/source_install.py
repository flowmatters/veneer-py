'''
Read Source project files, find installs of Source, and merge one with Veneer in a temporary
copy, without starting Source.

    info = read_project('Example.rsproj')       # the version it was saved in, its scenarios and plugins
    installs = find_installs()                  # the copies of Source on this computer
    copy = make_merged_copy(installs[0].path, veneer_folder, folder_for_copies)
    ...                                         # run copy.exe, Veneer's command line program
    copy.close()                                # delete it
'''
import os
import re
import shutil
import stat
import sys
import time
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple
from xml.etree import ElementTree

OLDEST_VERSION = (5, 0)     # find_installs and scan_folder leave out anything older

_VERSION = re.compile(r'\s*(\d+(?:\s*[.,]\s*\d+)*)')
_SAVED_WITH = re.compile(r'Application Version:([^;\r\n]*)')
_VENEER = 'FlowMatters.Source.Veneer'
_COPY_NAME = re.compile('[0-9a-f]{32}$')       # of a merged copy
_BAD_XML = (ElementTree.ParseError, LookupError, ValueError)    # the last two for encodings


class NotAProject(ValueError):
    '''The file isn't a Source project, or can't be read. The message says which.'''


class NotEnoughSpace(OSError):
    '''The drive has too little free space for a merged copy.'''


class Stopped(RuntimeError):
    '''The caller asked for this to stop.'''


@dataclass(frozen=True)
class ProjectInfo:
    path: Path
    version: Optional[str]      # of the Source that last saved it, such as '6.10.0.14373'. None if it can't be read
    scenarios: List[str]        # in the order of the file, '' for one with no name. Empty if they can't be read
    plugins: List[str]          # names of the plugins it lists, apart from Veneer


@dataclass(frozen=True)
class SourceInstall:
    path: Path
    version: str


@dataclass
class MergedCopy:
    '''
    A temporary copy of Source merged with Veneer. Keep this object until you close it: while it
    exists, no other program clears the copy up.
    '''
    path: Path
    exe: Path                   # Veneer's command line program
    _lock: Any = field(default=None, repr=False)

    def close(self) -> None:
        '''
        Delete the copy. Files still in use are left for remove_leftover_copies. Safe to call twice.
        '''
        lock, self._lock = self._lock, None
        if lock is None:
            return
        for attempt in range(5):    # a file can stay in use briefly after its program ends
            if _remove(self.path):
                break
            time.sleep(0.2)
        _release(lock, self.path)


def normalise_version(raw: Optional[str]) -> Optional[str]:
    '''The numbers a version starts with, separated by dots, or None if it doesn't start with one.'''
    match = _VERSION.match(raw or '')
    return '.'.join(re.findall(r'\d+', match.group(1))) if match else None


def version_key(version: str) -> Tuple[int, int]:
    '''The first two numbers of a version, for comparing: 6.10 is newer than 6.3.'''
    numbers = [int(n) for n in version.split('.')[:2]] + [0]
    return numbers[0], numbers[1]


def read_project(path) -> ProjectInfo:
    '''
    Read the details of a Source project (.rsproj) without opening it in Source.

    Raises NotAProject if the file is missing, can't be read or isn't a Source project. Details
    that can't be read are left empty.
    '''
    path = Path(path)
    try:
        if not path.is_file():
            raise NotAProject('There is no file %s' % path)
        with open(str(path), 'rb') as f:
            f.read(1)       # zipfile takes a file that is locked for one that isn't a zip
        with zipfile.ZipFile(str(path)) as z:
            members = {name.lower(): name for name in z.namelist()}
            if not any(name.endswith('.fdb') for name in members):
                raise NotAProject('%s isn\'t a Source project' % path)
            metadata = _read_metadata(_read_member(z, members.get('projectmetadata.xml')))
            history = _read_member(z, members.get('_creatormetadata.txt'))
    except (zipfile.BadZipFile, NotImplementedError, UnicodeDecodeError) as e:
        raise NotAProject('%s isn\'t a Source project, or is damaged' % path) from e
    except OSError as e:
        raise NotAProject('%s can\'t be read. Another program may be using it, or its drive may not be available' % path) from e

    # The history also holds the names of the people who saved the project, so keep only versions
    saves = [normalise_version(v) for v in _SAVED_WITH.findall(history.decode('utf-8', errors='replace'))]
    versions = [v for v in saves if v] or [normalise_version(metadata.findtext('Version'))]
    return ProjectInfo(
        path=path,
        version=versions[-1],
        scenarios=_names(metadata, 'Scenarios/ScenarioMetadata'),
        plugins=[n for n in _names(metadata, 'Plugins/PluginMetadata') if n and not n.startswith(_VENEER)])


def _read_member(z, name):
    if name is None:
        return b''
    try:
        return z.read(name)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError):    # damaged, encrypted or compressed in a new way
        return b''


def _read_metadata(content):
    try:
        return ElementTree.fromstring(content)
    except _BAD_XML:
        return ElementTree.Element('ProjectMetadata')


def _names(metadata, path):
    return [item.findtext('Name') or '' for item in metadata.findall(path)]


def _file_version(path) -> Optional[str]:
    '''The version in the resources of a Windows program or library, or None.'''
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL('version')
    api.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    api.GetFileVersionInfoSizeW.restype = wintypes.DWORD
    api.GetFileVersionInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    api.GetFileVersionInfoW.restype = wintypes.BOOL
    api.VerQueryValueW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(wintypes.UINT)]
    api.VerQueryValueW.restype = wintypes.BOOL

    size = api.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return None
    content = ctypes.create_string_buffer(size)
    value, length = ctypes.c_void_p(), wintypes.UINT()
    if not (api.GetFileVersionInfoW(str(path), 0, size, content)
            and api.VerQueryValueW(content, '\\', ctypes.byref(value), ctypes.byref(length)) and length.value >= 16):
        return None
    # VS_FIXEDFILEINFO: a signature, the version of the structure, then the version of the file
    high, low = ctypes.cast(value, ctypes.POINTER(wintypes.DWORD))[2:4]
    return '%d.%d.%d.%d' % (high >> 16, high & 0xffff, low >> 16, low & 0xffff)


def read_install(folder) -> Optional[SourceInstall]:
    '''
    The install of Source in this folder, of any version, or None.

    Without Source's main program, a folder is probably only a set of files for compiling plugins.
    '''
    folder = Path(folder)
    library = folder / 'RiverSystem.dll'
    try:
        if not (library.is_file() and (folder / 'RiverSystem.Forms.exe').is_file()):
            return None
    except OSError:         # such as a network drive that has gone away
        return None
    version = _file_version(library)
    return SourceInstall(folder, version) if version else None


def scan_folder(root, max_depth=6, max_entries=50000) -> List[SourceInstall]:
    '''
    The installs of Source in a folder and the folders in it, to a limited depth.

    Doesn't look inside an install or follow links, and stops after max_entries files and folders.
    '''
    found = []
    level = [str(root)]
    entries = 0
    for depth in range(max_depth + 1):
        below = []
        for folder in level:
            install = read_install(folder)
            if install:
                found.append(install)
                continue
            if depth == max_depth:
                continue
            try:
                with os.scandir(folder) as items:
                    for item in items:
                        entries += 1
                        if entries > max_entries:
                            return _usable(found)
                        if item.is_dir(follow_symlinks=False) and not _is_link(item.path):
                            below.append(item.path)
            except OSError:         # missing, or not allowed
                continue
        level = below
    return _usable(found)


def find_installs(remembered=(), program_files=None, installed_programs=None) -> List[SourceInstall]:
    '''
    The installs of Source on this computer, each once: those in the remembered folders, then in
    Program Files, then in Windows' list of installed programs.

    program_files: the Program Files folder to look in, instead of this computer's.
    installed_programs: folders to use instead of those in Windows' list.
    '''
    if program_files is None:
        program_files = os.environ.get('ProgramW6432') or os.environ.get('ProgramFiles') or r'C:\Program Files'
    if installed_programs is None:
        installed_programs = _installed_programs()
    folders = [str(f) for f in remembered]
    folders += [str(f) for f in sorted((Path(program_files) / 'eWater').glob('Source *'))]
    folders += [str(f) for f in installed_programs]

    found = {}
    for folder in folders:
        install = read_install(folder) if folder else None
        if install:
            found.setdefault(os.path.normcase(os.path.realpath(folder)), install)
    return _usable(found.values())


def _usable(installs):
    return [i for i in installs if version_key(i.version) >= OLDEST_VERSION]


def _installed_programs():
    '''The folders of programs in Windows' list that might be Source.'''
    if sys.platform != 'win32':
        return []
    import winreg
    folders = []
    for root, view in ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY),
                       (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY), (winreg.HKEY_CURRENT_USER, 0)):
        try:
            with winreg.OpenKey(root, r'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall', 0,
                                winreg.KEY_READ | view) as programs:
                for i in range(winreg.QueryInfoKey(programs)[0]):
                    try:
                        with winreg.OpenKey(programs, winreg.EnumKey(programs, i)) as program:
                            name = str(winreg.QueryValueEx(program, 'DisplayName')[0])
                            folder = str(winreg.QueryValueEx(program, 'InstallLocation')[0]).strip().strip('"')
                    except OSError:         # an entry without these values
                        continue
                    if folder and ('ewater' in name.lower() or 'source' in name.lower()):
                        folders.append(folder)
        except OSError:
            continue
    return folders


def registered_plugins(version: str, appdata=None) -> List[Path]:
    '''The plugins that the user has set this version of Source to load. Empty if there is no list.'''
    path = Path(appdata or os.environ.get('APPDATA', '')) / 'eWater' / 'Source' / (
        '%d.%d' % version_key(version)) / 'Plugins.xml'
    try:
        root = ElementTree.fromstring(path.read_bytes())
    except (OSError,) + _BAD_XML:
        return []
    # Which elements hold the paths varies, or may
    texts = [text.strip() for element in root.iter() for text in [element.text or ''] + list(element.attrib.values())]
    return [Path(text) for text in dict.fromkeys(texts) if text.lower().endswith('.dll')]


def _is_link(path) -> bool:
    '''Whether this is a link to a folder or file: a symbolic link or, on Windows, a junction.'''
    try:
        details = os.lstat(str(path))
    except OSError:
        return False
    return stat.S_ISLNK(details.st_mode) or (
        getattr(details, 'st_reparse_tag', 0) == getattr(stat, 'IO_REPARSE_TAG_MOUNT_POINT', -1))


def _is_dead_link(path) -> bool:
    '''
    Whether this is a link to something that has gone. Raises OSError if that can't be told, such as
    when a network drive can't be reached.
    '''
    if not _is_link(path):
        return False
    try:
        os.stat(str(path))
        return False
    except OSError as e:
        # File not found, path not found, or a link that leads to itself. The type of the error
        # isn't enough: a network path that can't be reached is a FileNotFoundError too
        if getattr(e, 'winerror', None) not in (2, 3, 1921):
            raise
    os.lstat(str(path))         # fails if the folder that holds the link has gone too
    return True


def make_merged_copy(source_dir, veneer_dir, root, min_free=10**9, cancelled=lambda: False) -> MergedCopy:
    '''
    Merge an install of Source with a Veneer, in a new folder in root. Windows only.

    Source's files win where both have one, except that Veneer's own files in Source's folder are
    left out. Source's subfolders are linked to, not copied, where possible. Neither folder is
    changed, but a program that writes to a linked folder in the copy writes to Source's.

    Raises OSError if something can't be copied. Files in linked folders aren't checked.

    min_free: the free space needed, in bytes. Raises NotEnoughSpace if there is less.
    cancelled: asked before copying each file. If it returns True, this removes what it has made
    and raises Stopped.
    '''
    source, veneer, root = [Path(os.path.abspath(str(p))) for p in (source_dir, veneer_dir, root)]
    exe_name = _VENEER + 'Cmd.exe'
    if not (veneer / exe_name).is_file():
        raise FileNotFoundError('There is no %s in %s' % (exe_name, veneer))
    real_root = Path(os.path.realpath(str(root)))
    for folder in (source, veneer):
        if Path(os.path.realpath(str(folder))) in [real_root] + list(real_root.parents):
            raise ValueError('The copies can\'t be made in %s, which is inside %s' % (root, folder))
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(str(root)).free < min_free:
        raise NotEnoughSpace('There is less than %.1f GB free on the drive of %s' % (min_free / 1e9, root))

    def copy_file(a, b):
        if cancelled():
            raise Stopped('Stopped while copying Source')
        shutil.copyfile(str(a), str(b))     # the contents only: not, for example, the mark of a downloaded file

    path, lock = _new_copy(root)
    copy = MergedCopy(path, path / exe_name, lock)
    try:
        _copy_tree(veneer, path, copy_file)
        for item in sorted(source.iterdir()):
            target = path / item.name
            if _is_dead_link(item):
                continue
            if not item.is_dir():
                if item.suffix.lower() != '.pdb' and not item.name.lower().startswith(_VENEER.lower()):
                    copy_file(item, target)
                continue
            if target.exists():
                if not _has_all_files_of(item, target):
                    _copy_tree(item, target, copy_file)
                    continue
                _remove(target)
            if not _link(item, target):
                _copy_tree(item, target, copy_file)
    except BaseException:
        copy.close()
        raise
    return copy


def remove_leftover_copies(root) -> int:
    '''Delete the merged copies in root that no program has open. Returns how many were removed.'''
    root = Path(os.path.abspath(str(root)))
    removed = 0
    for lock_path in sorted(root.glob('*.lock')):
        path = lock_path.with_suffix('')
        if not _COPY_NAME.match(path.name):
            continue
        try:
            lock = open(str(lock_path), 'r+')
        except OSError:
            continue
        try:
            _take(lock)
        except OSError:             # in use
            lock.close()
            continue
        existed = path.exists()
        _remove(path)
        _release(lock, path)
        removed += existed and not path.exists()

    # Without a lock, a copy may be one whose lock was deleted. Leave recent ones alone
    for path in sorted(root.glob('*')):
        try:
            if (_COPY_NAME.match(path.name) and path.is_dir() and not _lock_path(path).exists()
                    and time.time() - path.stat().st_mtime > 86400):
                removed += _remove(path)
        except OSError:             # another program has just removed it
            continue
    return removed


def _new_copy(root):
    '''The path for a new merged copy, and its lock file, open and locked.'''
    for attempt in range(5):
        path = root / uuid.uuid4().hex
        lock = open(str(_lock_path(path)), 'w')
        try:
            _take(lock)
            return path, lock
        except OSError as e:        # another program clearing up can take it first
            error = e
            _release(lock, path)
    raise error


def _lock_path(path):
    return path.with_name(path.name + '.lock')


def _take(lock):
    '''Lock an open file until it is closed or this program ends, however it ends.'''
    import msvcrt
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)


def _release(lock, path):
    '''Give up the lock of a merged copy, and delete its file if nothing is left of the copy.'''
    lock.close()
    if not path.exists():
        try:
            os.unlink(str(_lock_path(path)))
        except OSError:
            pass


def _copy_tree(source, target, copy_file):
    '''Copy the files in a folder, at any depth, into another that may exist, replacing files there.'''
    target.mkdir(exist_ok=True)
    if os.lstat(str(target)).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError('%s is a link, so copying to it would change what it leads to' % target)
    for item in sorted(source.iterdir()):
        if _is_dead_link(item):
            continue
        if item.is_dir():
            _copy_tree(item, target / item.name, copy_file)
        else:
            copy_file(item, target / item.name)


def _has_all_files_of(folder, other):
    return all((folder / p.relative_to(other)).exists() for p in other.rglob('*') if p.is_file())


def _link(source, link) -> bool:
    '''Make a junction, which needs no administrator rights. Returns whether it can be used.'''
    import _winapi
    try:
        _winapi.CreateJunction(str(source), str(link))
        os.listdir(str(link))       # one to a network folder can be made, but not used
        return True
    except OSError:
        _remove(link)
        return False


def _remove(path) -> bool:
    '''
    Delete a file or folder, but never what a link in it leads to. Leaves files that are in use, and
    returns whether everything was deleted.
    '''
    path = str(path)
    # Everything is decided from one look at the path itself. If that fails, it could be a link
    try:
        details = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    is_folder = details.st_file_attributes & stat.FILE_ATTRIBUTE_DIRECTORY
    is_link = details.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    try:
        if is_folder:
            if is_link or all([_remove(os.path.join(path, name)) for name in os.listdir(path)]):
                os.rmdir(path)      # for a link, this removes only the link
                return True
            return False
        try:
            os.unlink(path)
        except PermissionError:
            if is_link:
                return False
            os.chmod(path, stat.S_IWRITE)       # it may be read-only
            os.unlink(path)
        return True
    except OSError:
        return False
