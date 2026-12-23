'''
Read Source project files and find installs of Source, without starting Source.

    info = read_project('Example.rsproj')       # the version it was saved in, its scenarios and plugins
    installs = find_installs()                  # the copies of Source on this computer
'''
import os
import re
import stat
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
from xml.etree import ElementTree

OLDEST_VERSION = (5, 0)     # find_installs and scan_folder leave out anything older

_VERSION = re.compile(r'\s*(\d+(?:\s*[.,]\s*\d+)*)')
_SAVED_WITH = re.compile(r'Application Version:([^;\r\n]*)')
_VENEER = 'FlowMatters.Source.Veneer'


class NotAProject(ValueError):
    '''The file isn't a Source project, or can't be read. The message says which.'''


@dataclass(frozen=True)
class ProjectInfo:
    path: Path
    version: Optional[str]      # of the Source that last saved it, such as '6.10.0.14373'. None if it can't be read
    scenarios: List[str]        # in the order of the file. Empty if they can't be read
    plugins: List[str]          # names of the plugins it lists, apart from Veneer


@dataclass(frozen=True)
class SourceInstall:
    path: Path
    version: str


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
    if not path.is_file():
        raise NotAProject('There is no file %s' % path)
    try:
        with open(str(path), 'rb') as f:
            f.read(1)       # zipfile takes a file that is locked for one that isn't a zip
        with zipfile.ZipFile(str(path)) as z:
            members = {name.lower(): name for name in z.namelist()}
            if not any(name.endswith('.fdb') for name in members):
                raise NotAProject('%s isn\'t a Source project' % path)
            metadata = _read_metadata(_read_member(z, members.get('projectmetadata.xml')))
            history = _read_member(z, members.get('_creatormetadata.txt'))
    except zipfile.BadZipFile as e:
        raise NotAProject('%s isn\'t a Source project, or is damaged' % path) from e
    except OSError as e:
        raise NotAProject('%s can\'t be read. Another program may be using it' % path) from e

    # The history also holds the names of the people who saved the project, so keep only versions
    saves = [normalise_version(v) for v in _SAVED_WITH.findall(history.decode('utf-8', errors='replace'))]
    versions = [v for v in saves if v] or [normalise_version(metadata.findtext('Version'))]
    return ProjectInfo(
        path=path,
        version=versions[-1],
        scenarios=_names(metadata, 'Scenarios/ScenarioMetadata'),
        plugins=[n for n in _names(metadata, 'Plugins/PluginMetadata') if not n.startswith(_VENEER)])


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
    except ElementTree.ParseError:
        return ElementTree.Element('ProjectMetadata')


def _names(metadata, path):
    return [name for name in (item.findtext('Name') for item in metadata.findall(path)) if name]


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
    if not (library.is_file() and (folder / 'RiverSystem.Forms.exe').is_file()):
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
    except (OSError, ElementTree.ParseError):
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
