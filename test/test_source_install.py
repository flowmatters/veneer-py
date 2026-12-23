"""Reading Source project files and finding installs of Source, without starting either.

The projects are zips invented here, and the installs are folders of empty files, with
source_install._file_version replaced to give their versions.
"""
import errno
import os
import sys
import types
import zipfile
from pathlib import Path

import pytest

from veneer import source_install
from veneer.source_install import (
    NotAProject, SourceInstall, find_installs, normalise_version, read_install, read_project,
    registered_plugins, scan_folder, version_key)

windows_only = pytest.mark.skipif(sys.platform != 'win32', reason='needs Windows')

EMPTY_ZIP = b'PK\x05\x06' + b'\0' * 18
AWKWARD = 'Модель & 100% é'


def make_project(tmp_path, version='6.10.0.14373', scenarios=('Scenario 1',), plugins=(), saves=(),
                 user='someone', raw_xml=None, names=('ProjectMetadata.xml', '_CreatorMetadata.txt', 'E2Project.fdb')):
    """saves: the version of each save, in order, or None to leave the history out."""
    xml = raw_xml if raw_xml is not None else (
        '<?xml version="1.0" encoding="utf-8"?><ProjectMetadata><Name>Example</Name><Version>%s</Version>'
        '<Scenarios>%s</Scenarios><Plugins>%s</Plugins></ProjectMetadata>' % (
            version,
            ''.join('<ScenarioMetadata><Name>%s</Name><InputSets><InputSetMetadata><Name>Default</Name>'
                    '</InputSetMetadata></InputSets></ScenarioMetadata>' % s for s in scenarios),
            ''.join('<PluginMetadata><Name>%s</Name></PluginMetadata>' % p for p in plugins)))
    metadata, history, database = names
    path = tmp_path / 'Example.rsproj'
    with zipfile.ZipFile(str(path), 'w') as z:
        z.writestr(metadata, b'\xef\xbb\xbf' + xml.encode('utf-8'))
        if saves is not None:
            z.writestr(history, ''.join('Project saved by %s; Application Version: %s; Date: 1/01/2020\r\n' % (user, s)
                                        for s in saves))
        z.writestr(database, b'\x01\x00')
    return path


@pytest.fixture
def versions(monkeypatch):
    """The version of each RiverSystem.dll made by make_install, by path."""
    known = {}
    monkeypatch.setattr(source_install, '_file_version', lambda path: known.get(real(path)))
    return known


def real(path):
    return os.path.normcase(os.path.realpath(str(path)))


@pytest.fixture
def make_install(versions):
    def make(folder, version, main_program=True):
        folder.mkdir(parents=True)
        (folder / 'RiverSystem.dll').write_bytes(b'')
        if main_program:
            (folder / 'RiverSystem.Forms.exe').write_bytes(b'')
        versions[real(folder / 'RiverSystem.dll')] = version
        return folder
    return make


@pytest.fixture
def unreachable(monkeypatch):
    """Makes a folder fail as one on a network drive that has gone away does."""
    def make(folder):
        is_file = Path.is_file

        def failing(path):
            if str(path).startswith(str(folder)):
                raise OSError(errno.EINVAL, 'The specified network name is no longer available', str(path), 64)
            return is_file(path)
        monkeypatch.setattr(Path, 'is_file', failing)
    return make


def junction(target, link):
    import _winapi
    _winapi.CreateJunction(str(target), str(link))


@pytest.mark.parametrize('raw, expected', [
    ('5.60.0.1001', '5.60.0.1001'), ('  6.2.0.2001  ', '6.2.0.2001'), ('5, 60, 0, 1001', '5.60.0.1001'),
    ('5.60.0.1001 (release build)', '5.60.0.1001'), ('5.60.0.1001-beta', '5.60.0.1001'), ('6.2.0', '6.2.0'),
    ('4.3.1.h.0', '4.3.1'), ('', None), ('   ', None), ('unknown', None), (None, None)])
def test_versions_are_normalised(raw, expected):
    assert normalise_version(raw) == expected


def test_versions_compare_as_numbers():
    assert version_key('6.10.0.1') > version_key('6.3.0.9')
    assert version_key('6.10.0.1') == version_key('6.10.5')


def test_the_last_save_gives_the_version(tmp_path):
    info = read_project(make_project(tmp_path, version='5.1.0', saves=['5.40.0.1002', '6.2.0.2001', 'garbage']))
    assert info.version == '6.2.0.2001'


@pytest.mark.parametrize('saves', [None, [], ['garbage']])
def test_metadata_gives_the_version_when_there_are_no_saves(tmp_path, saves):
    assert read_project(make_project(tmp_path, version='6.10.0.14373', saves=saves)).version == '6.10.0.14373'


def test_nothing_from_the_save_history_but_the_version_is_kept(tmp_path):
    info = read_project(make_project(tmp_path, saves=['6.2.0.1'], user='SOMEONE'))
    assert info.version == '6.2.0.1'
    assert 'SOMEONE' not in repr(info)


def test_scenarios_keep_their_order_and_repeats(tmp_path):
    assert read_project(make_project(tmp_path, scenarios=['Dry', '2010', 'Dry'])).scenarios == ['Dry', '2010', 'Dry']


def test_a_scenario_without_a_name_keeps_its_place(tmp_path):
    assert read_project(make_project(tmp_path, scenarios=['', 'Dry', 'Dry'])).scenarios == ['', 'Dry', 'Dry']


def test_entries_without_a_name_element(tmp_path):
    info = read_project(make_project(tmp_path, raw_xml=(
        '<ProjectMetadata><Scenarios><ScenarioMetadata/><ScenarioMetadata><Name>Dry</Name></ScenarioMetadata></Scenarios>'
        '<Plugins><PluginMetadata/></Plugins></ProjectMetadata>')))
    assert (info.scenarios, info.plugins) == (['', 'Dry'], [])


def test_a_name_keeps_its_spaces(tmp_path):
    assert read_project(make_project(tmp_path, scenarios=[' 12 '])).scenarios == [' 12 ']


def test_veneer_is_not_listed_as_a_plugin(tmp_path):
    p = make_project(tmp_path, plugins=['FlowMatters.Source.Veneer', 'Example.Plugin'])
    assert read_project(p).plugins == ['Example.Plugin']


def test_file_names_in_any_case(tmp_path):
    p = make_project(tmp_path, saves=['6.2.0.1'], scenarios=['Dry'],
                     names=('projectmetadata.xml', '_CREATORMETADATA.TXT', 'E2PROJECT.FDB'))
    info = read_project(p)
    assert (info.path, info.version, info.scenarios) == (p, '6.2.0.1', ['Dry'])


def test_a_missing_file(tmp_path):
    with pytest.raises(NotAProject, match='no file'):
        read_project(tmp_path / 'Example.rsproj')


@windows_only
def test_a_locked_file(tmp_path):
    import msvcrt
    p = make_project(tmp_path)
    with open(str(p), 'r+b') as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, os.path.getsize(str(p)))
        try:
            with pytest.raises(NotAProject, match='can\'t be read'):
                read_project(p)
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, os.path.getsize(str(p)))


def test_unreadable_details_are_not_fatal(tmp_path):
    info = read_project(make_project(tmp_path, raw_xml='<broken'))
    assert (info.version, info.scenarios, info.plugins) == (None, [], [])


@pytest.mark.parametrize('encoding', ['unknown-1', 'shift_jis'])
def test_details_in_an_encoding_that_cannot_be_read(tmp_path, encoding):
    p = make_project(tmp_path, saves=['6.2.0.1'])
    with zipfile.ZipFile(str(p), 'w') as z:
        z.writestr('ProjectMetadata.xml', '<?xml version="1.0" encoding="%s"?><ProjectMetadata/>' % encoding)
        z.writestr('E2Project.fdb', b'')
    assert read_project(p).scenarios == []


@pytest.mark.parametrize('offset, value', [(6, b'\xff\xff'), (46, b'\xff')])
def test_a_damaged_list_of_files_is_refused(tmp_path, offset, value):
    # The version needed to read the first file, and its name, marked as UTF-8
    p = make_project(tmp_path, names=('é.xml', '_CreatorMetadata.txt', 'E2Project.fdb'))
    content = p.read_bytes()
    at = content.index(b'PK\x01\x02') + offset
    p.write_bytes(content[:at] + value + content[at + len(value):])
    with pytest.raises(NotAProject, match='damaged'):
        read_project(p)


def test_a_project_that_cannot_be_reached(tmp_path, unreachable):
    p = make_project(tmp_path)
    unreachable(tmp_path)
    with pytest.raises(NotAProject, match='can\'t be read'):
        read_project(p)


def test_a_damaged_member_is_not_fatal(tmp_path):
    p = make_project(tmp_path, saves=['6.2.0.1'])
    content = p.read_bytes()
    at = content.index(b'<ProjectMetadata>')
    p.write_bytes(content[:at] + b'X' * 17 + content[at + 17:])       # its checksum no longer matches
    info = read_project(p)
    assert (info.version, info.scenarios) == ('6.2.0.1', [])


@pytest.mark.parametrize('content', [b'', b'not a zip', EMPTY_ZIP])
def test_other_files_are_refused(tmp_path, content):
    p = tmp_path / 'Example.rsproj'
    p.write_bytes(content)
    with pytest.raises(NotAProject):
        read_project(p)


def test_a_zip_without_a_database_is_refused(tmp_path):
    p = make_project(tmp_path, names=('ProjectMetadata.xml', '_CreatorMetadata.txt', 'other.txt'))
    with pytest.raises(NotAProject):
        read_project(p)


def test_a_folder_is_refused(tmp_path):
    with pytest.raises(NotAProject):
        read_project(tmp_path)


def test_awkward_paths(tmp_path):
    folder = tmp_path / AWKWARD
    folder.mkdir()
    assert read_project(str(make_project(folder, scenarios=['é']))).scenarios == ['é']


@windows_only
def test_file_version_of_a_real_file(tmp_path):
    version = source_install._file_version(os.path.join(os.environ['SystemRoot'], 'System32', 'kernel32.dll'))
    assert [part.isdigit() for part in version.split('.')] == [True] * 4
    assert version.startswith('%d.' % sys.getwindowsversion().major)
    text = tmp_path / 'a.dll'
    text.write_text('text')
    assert source_install._file_version(text) is None
    assert source_install._file_version(tmp_path / 'missing.dll') is None


def test_an_install_is_read(tmp_path, make_install):
    folder = make_install(tmp_path / AWKWARD, '6.10.0.14373')
    assert read_install(str(folder)) == SourceInstall(folder, '6.10.0.14373')


def test_an_install_needs_the_main_program(tmp_path, make_install):
    assert read_install(make_install(tmp_path / 'a', '6.10.0.1', main_program=False)) is None


def test_an_install_needs_a_version(tmp_path, make_install):
    assert read_install(make_install(tmp_path / 'a', None)) is None
    assert read_install(tmp_path / 'missing') is None


def test_a_copy_inside_an_install_is_ignored(tmp_path, make_install):
    outer = make_install(tmp_path / 'x' / 'Source', '6.10.0.1')
    make_install(outer / 'Backup', '6.3.0.1')
    assert [i.path for i in scan_folder(tmp_path)] == [outer]


def test_the_folder_scanned_may_be_the_install(tmp_path, make_install):
    folder = make_install(tmp_path / 'Source', '6.10.0.1')
    assert [i.path for i in scan_folder(folder)] == [folder]


@windows_only
def test_scan_does_not_follow_links(tmp_path, make_install):
    elsewhere = make_install(tmp_path / 'elsewhere' / 'Source', '6.10.0.1')
    (tmp_path / 'root').mkdir()
    junction(elsewhere, tmp_path / 'root' / 'link')
    assert scan_folder(tmp_path / 'root') == []


def test_scan_stops_at_its_limits(tmp_path, make_install):
    make_install(tmp_path / 'a' / 'b' / 'c', '6.10.0.1')
    assert len(scan_folder(tmp_path, max_depth=3)) == 1
    assert scan_folder(tmp_path, max_depth=2) == []
    assert scan_folder(tmp_path, max_entries=2) == []


def test_scanning_a_missing_folder_finds_nothing(tmp_path):
    assert scan_folder(tmp_path / 'missing') == []


def test_installs_are_found_once_in_order(tmp_path, make_install):
    program_files = tmp_path / 'Program Files'
    first = make_install(program_files / 'eWater' / 'Source 6.10.0', '6.10.0.1')
    second = make_install(program_files / 'eWater' / 'Source 6.3.0', '6.3.0.1')
    other = make_install(tmp_path / 'Other', '6.1.0.1')
    make_install(program_files / 'eWater' / 'Insight', '6.1.0.1')
    installed = ['', str(second) + os.sep, str(other), str(tmp_path / 'gone')]
    found = find_installs(remembered=[second], program_files=program_files, installed_programs=installed)
    assert [i.path for i in found] == [second, first, other]


def test_an_unreachable_folder_does_not_hide_the_others(tmp_path, make_install, unreachable):
    gone = make_install(tmp_path / 'gone', '6.10.0.1')
    here = make_install(tmp_path / 'here', '6.10.0.1')
    unreachable(gone)
    found = find_installs([gone, here], program_files=tmp_path / 'none', installed_programs=[])
    assert [i.path for i in found] == [here]


@windows_only
def test_windows_list_of_programs(monkeypatch):
    programs = {
        ('HKLM', 64): {'a': {'DisplayName': 'eWater Source 6.10', 'InstallLocation': '"C:\\a"'}, 'b': {'DisplayName': 'Source'}},
        ('HKLM', 32): {'c': {'DisplayName': 'EWATER tools', 'InstallLocation': 'C:\\c'}},
        ('HKCU', 0): {'d': {'DisplayName': 'Other', 'InstallLocation': 'C:\\d'},
                      'e': {'DisplayName': 'Source 5', 'InstallLocation': 'C:\\e'}}}

    class Key(dict):
        def __enter__(self): return self
        def __exit__(self, *args): pass

    def open_key(root, name, reserved=0, access=0):
        return Key(root[name] if isinstance(root, dict) else programs[root, access])

    def value(key, name):
        if name not in key:
            raise FileNotFoundError(name)
        return key[name], 1
    monkeypatch.setitem(sys.modules, 'winreg', types.SimpleNamespace(
        HKEY_LOCAL_MACHINE='HKLM', HKEY_CURRENT_USER='HKCU', KEY_WOW64_64KEY=64, KEY_WOW64_32KEY=32, KEY_READ=0,
        OpenKey=open_key, QueryInfoKey=lambda key: (len(key), 0, 0), EnumKey=lambda key, i: list(key)[i],
        QueryValueEx=value))
    assert source_install._installed_programs() == ['C:\\a', 'C:\\c', 'C:\\e']


def test_versions_before_5_are_left_out(tmp_path, make_install):
    old = make_install(tmp_path / 'eWater' / 'Source 4.3.1', '4.3.1.0')
    assert read_install(old).version == '4.3.1.0'
    assert find_installs([old], program_files=tmp_path, installed_programs=[old]) == []
    assert scan_folder(tmp_path) == []


@windows_only
def test_this_computer_can_be_searched():
    assert isinstance(find_installs(), list)


def plugins_file(appdata, content):
    folder = appdata / 'eWater' / 'Source' / '6.10'
    folder.mkdir(parents=True)
    (folder / 'Plugins.xml').write_text(content, encoding='utf-8')


def test_registered_plugins_reads_any_dll_path(tmp_path):
    plugins_file(tmp_path, r'<X><Path> C:\p\Example.Plugin.dll </Path><Y file="C:\q\Other.DLL"/><Name>Example</Name>'
                           r'<Path>C:\p\Example.Plugin.dll</Path></X>')
    assert [str(p) for p in registered_plugins('6.10.0.14373', tmp_path)] == [
        r'C:\p\Example.Plugin.dll', r'C:\q\Other.DLL']


def test_no_list_of_plugins(tmp_path):
    assert registered_plugins('6.10.0.14373', tmp_path) == []


def test_a_broken_list_of_plugins(tmp_path):
    plugins_file(tmp_path, '<X><Path>C:')
    assert registered_plugins('6.10.0.14373', tmp_path) == []


def test_a_list_of_plugins_in_an_unknown_encoding(tmp_path):
    plugins_file(tmp_path, '<?xml version="1.0" encoding="unknown-1"?><X/>')
    assert registered_plugins('6.10.0.14373', tmp_path) == []
