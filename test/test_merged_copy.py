"""A temporary copy of Source merged with Veneer: what goes in it, and that deleting it
never touches the Source it links to."""
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from veneer import source_install
from veneer.source_install import NotEnoughSpace, Stopped, make_merged_copy, remove_leftover_copies

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='needs Windows')

REPO = str(Path(__file__).resolve().parents[1])


def is_link(path):
    return os.lstat(str(path)).st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT


def write(folder, files):
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return folder


def snapshot(folder):
    return {str(p.relative_to(folder)): (p.read_text() if p.is_file() else None, p.stat().st_mtime_ns)
            for p in sorted(folder.rglob('*'))}


SOURCE = {'a.dll': 'source', 'both.dll': 'source', 'a.PDB': 'source', 'Plugins/p.dll': 'source',
          'runtimes/r.dll': 'source'}
VENEER = {'both.dll': 'veneer', 'FlowMatters.Source.VeneerCmd.exe': 'veneer', 'runtimes/v.dll': 'veneer',
          'Only/o.dll': 'veneer'}


@pytest.fixture
def src(tmp_path):
    return write(tmp_path / 'src', SOURCE)


@pytest.fixture
def ven(tmp_path):
    return write(tmp_path / 'ven', VENEER)


@pytest.fixture
def root(tmp_path):
    return tmp_path / 'copies'


def in_child(code, *args):
    """Run code in another Python process that can import veneer. It prints a line when ready."""
    p = subprocess.Popen([sys.executable, '-c', 'import sys, os; sys.path.insert(0, %r)\n'
                          'from veneer.source_install import *\n%s' % (REPO, code)] + [str(a) for a in args],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    line = p.stdout.readline().decode().strip()
    assert line, 'the child process failed'
    return p, line


def test_layout(src, ven, root):
    c = make_merged_copy(src, ven, root)
    assert c.path.parent == root
    assert c.exe == c.path / 'FlowMatters.Source.VeneerCmd.exe' and c.exe.read_text() == 'veneer'
    assert (c.path / 'a.dll').read_text() == 'source'
    assert (c.path / 'both.dll').read_text() == 'source'
    assert not (c.path / 'a.PDB').exists()
    assert (c.path / 'Plugins' / 'p.dll').exists() and is_link(c.path / 'Plugins')
    assert (c.path / 'runtimes' / 'r.dll').exists() and (c.path / 'runtimes' / 'v.dll').exists()
    assert not is_link(c.path / 'runtimes')
    assert (c.path / 'Only' / 'o.dll').exists()


def test_a_veneer_already_in_source_does_not_win(src, ven, root):
    write(src, {'FlowMatters.Source.Veneer.dll': 'source', 'flowmatters.source.VeneerOld.dll': 'source'})
    write(ven, {'FlowMatters.Source.Veneer.dll': 'veneer'})
    c = make_merged_copy(src, ven, root)
    assert (c.path / 'FlowMatters.Source.Veneer.dll').read_text() == 'veneer'
    assert not (c.path / 'FlowMatters.Source.VeneerOld.dll').exists()


def test_a_shared_folder_with_all_of_veneers_files_is_linked(src, ven, root):
    write(src, {'runtimes/v.dll': 'source', 'runtimes/deep/d.dll': 'source'})
    write(ven, {'runtimes/deep/d.dll': 'veneer'})
    c = make_merged_copy(src, ven, root)
    assert is_link(c.path / 'runtimes') and (c.path / 'runtimes' / 'v.dll').read_text() == 'source'


def test_a_shared_folder_missing_some_is_copied(src, ven, root):
    write(src, {'runtimes/deep/s.dll': 'source', 'runtimes/deep/d.dll': 'source', 'runtimes/new/n.dll': 'source'})
    write(ven, {'runtimes/deep/d.dll': 'veneer', 'runtimes/deep/v.dll': 'veneer'})
    before = snapshot(src)
    c = make_merged_copy(src, ven, root)
    copied = {str(p.relative_to(c.path / 'runtimes')).replace('\\', '/'): p.read_text()
              for p in (c.path / 'runtimes').rglob('*') if p.is_file()}
    assert copied == {'r.dll': 'source', 'v.dll': 'veneer', 'deep/s.dll': 'source', 'deep/d.dll': 'source',
                      'deep/v.dll': 'veneer', 'new/n.dll': 'source'}
    assert snapshot(src) == before


@pytest.mark.parametrize('files', [0, 1, 3, 6])
def test_cancelling_part_way(src, ven, root, files):
    before = snapshot(src)
    asked = []

    def cancelled():
        asked.append(1)
        return len(asked) > files
    with pytest.raises(Stopped):
        make_merged_copy(src, ven, root, cancelled=cancelled)
    assert len(asked) == files + 1
    assert not list(root.iterdir())
    assert snapshot(src) == before


def test_closing_never_touches_source(src, ven, root):
    before = snapshot(src)
    c = make_merged_copy(src, ven, root)
    c.close()
    c.close()
    assert snapshot(src) == before and not c.path.exists() and not list(root.iterdir())


def test_a_link_deeper_in_a_copy_is_not_followed(src, ven, root):
    import _winapi
    before = snapshot(src)
    c = make_merged_copy(src, ven, root)
    _winapi.CreateJunction(str(src / 'Plugins'), str(c.path / 'Only' / 'link'))
    c.close()
    assert snapshot(src) == before and not c.path.exists()


def test_a_copy_in_use_is_kept(src, ven, root):
    p, path = in_child('c = make_merged_copy(*sys.argv[1:]); print(c.path.name, flush=True); sys.stdin.read()',
                       src, ven, root)
    try:
        before = snapshot(root / path)
        assert remove_leftover_copies(root) == 0
        assert snapshot(root / path) == before
    finally:
        p.communicate()
    assert remove_leftover_copies(root) == 1


def test_a_copy_left_by_a_killed_program_is_removed(src, ven, root):
    before = snapshot(src)
    p, path = in_child('c = make_merged_copy(*sys.argv[1:]); print(c.path.name, flush=True); os._exit(1)',
                       src, ven, root)
    p.communicate()
    assert (root / path).exists()
    assert remove_leftover_copies(root) == 1
    assert not list(root.iterdir()) and snapshot(src) == before


def test_folders_without_a_lock_are_kept_for_a_day(root):
    new, old, other = root / uuid.uuid4().hex, root / uuid.uuid4().hex, root / 'Documents'
    for folder in (new, old, other):
        write(folder, {'a.txt': 'a'})
    two_days_ago = time.time() - 2 * 86400
    for folder in (old, other):
        os.utime(str(folder), (two_days_ago, two_days_ago))
    assert remove_leftover_copies(root) == 1
    assert sorted(root.iterdir()) == sorted([new, other])


def test_only_merged_copies_are_removed(root):
    files = {'Gemfile': 'a', 'Gemfile.lock': '', 'Documents/a.txt': 'a', 'Documents.lock': '', 'other.lock': ''}
    write(root, files)
    before = snapshot(root)
    assert remove_leftover_copies(root) == 0
    assert snapshot(root) == before


def test_a_link_that_cannot_be_examined_is_left_alone(src, ven, root, monkeypatch):
    before = snapshot(src)
    c = make_merged_copy(src, ven, root)
    link, real, calls = str(c.path / 'Plugins'), os.lstat, []

    def lstat(path, *args, **kwargs):
        if str(path) == link:
            calls.append(path)
            if len(calls) % 2 == failing:
                raise OSError('drive error')
        return real(path, *args, **kwargs)
    for failing in (0, 1):
        monkeypatch.setattr(os, 'lstat', lstat)
        assert source_install._remove(c.path) == (not os.path.lexists(str(c.path)))
        monkeypatch.setattr(os, 'lstat', real)
        assert snapshot(src) == before
        if not os.path.lexists(link):
            break
    c.close()
    assert snapshot(src) == before and not c.path.exists()


def test_a_link_that_can_be_neither_used_nor_removed(src, ven, root, monkeypatch):
    before = snapshot(src)
    failed = set()

    def once(name):
        real = getattr(os, name)

        def failing(path, *args, **kwargs):
            if str(path).startswith(str(root)) and name not in failed and is_link(path):
                failed.add(name)
                raise OSError('drive error')
            return real(path, *args, **kwargs)
        monkeypatch.setattr(os, name, failing)

    def samefile(a, b):
        raise OSError('drive error')
    once('listdir')
    once('rmdir')
    monkeypatch.setattr(os.path, 'samefile', samefile)      # copyfile's own check
    with pytest.raises(OSError, match='link'):
        make_merged_copy(src, ven, root)
    monkeypatch.undo()
    assert failed == {'listdir', 'rmdir'}
    assert snapshot(src) == before and not list(root.iterdir())


def test_nothing_is_copied_through_a_link(src, ven, root, monkeypatch):
    # Two folders of Source with names that are the same in the copy
    extra = write(src.parent / 'x' / 'PLUGINS', {'q.dll': 'source'})
    before = snapshot(src)
    real = Path.iterdir
    monkeypatch.setattr(Path, 'iterdir', lambda self: iter(list(real(self)) + ([extra] if self == src else [])))
    with pytest.raises(OSError, match='PLUGINS|Plugins'):
        make_merged_copy(src, ven, root)
    monkeypatch.undo()
    assert snapshot(src) == before and not list(root.iterdir())


def test_another_program_clearing_up_at_that_moment(src, ven, root, monkeypatch):
    real, calls = source_install._take, []

    def take(lock):
        calls.append(lock)
        if len(calls) == 1:
            raise PermissionError(13, 'Permission denied')
        return real(lock)
    monkeypatch.setattr(source_install, '_take', take)
    c = make_merged_copy(src, ven, root)
    assert c.exe.exists()
    c.close()
    assert remove_leftover_copies(root) == 0 and not list(root.iterdir())


def test_a_folder_that_goes_while_clearing_up(root, monkeypatch):
    folder = root / uuid.uuid4().hex
    write(folder, {'a.txt': 'a'})
    real = Path.is_dir

    def is_dir(self):
        found = real(self)
        if self == folder:
            source_install._remove(folder)
        return found
    monkeypatch.setattr(Path, 'is_dir', is_dir)
    assert remove_leftover_copies(root) == 0


def test_read_only_files_made_in_the_copy(src, ven, root):
    c = make_merged_copy(src, ven, root)
    write(c.path, {'made.txt': 'a'})
    os.chmod(str(c.path / 'made.txt'), stat.S_IREAD)
    c.close()
    assert not list(root.iterdir())


def test_source_moved_while_the_copy_is_open(src, ven, root):
    c = make_merged_copy(src, ven, root)
    src.rename(src.parent / 'moved')
    c.close()
    assert not list(root.iterdir()) and (src.parent / 'moved' / 'Plugins' / 'p.dll').exists()


def test_a_dead_link_in_source_is_left_out(src, ven, root):
    import _winapi
    gone = write(src.parent / 'gone', {'a': 'a'})
    _winapi.CreateJunction(str(gone), str(src / 'Old'))
    gone.rename(src.parent / 'elsewhere')
    c = make_merged_copy(src, ven, root)
    assert c.exe.exists() and not os.path.lexists(str(c.path / 'Old'))


def test_a_dead_link_in_a_folder_that_is_copied_is_left_out(src, ven, root):
    import _winapi
    gone = write(src.parent / 'gone', {'a': 'a'})
    _winapi.CreateJunction(str(gone), str(src / 'runtimes' / 'Old'))
    gone.rename(src.parent / 'elsewhere')
    c = make_merged_copy(src, ven, root)
    assert sorted(p.name for p in (c.path / 'runtimes').iterdir()) == ['r.dll', 'v.dll']


@pytest.mark.parametrize('folder', ['.', 'runtimes'])
@pytest.mark.parametrize('code', [53, 67])
def test_a_link_that_cannot_be_reached_is_not_a_dead_link(src, ven, root, monkeypatch, folder, code):
    """Windows reports a network folder that can't be reached much like one that doesn't exist."""
    import _winapi
    link = src / folder / 'Shared'
    _winapi.CreateJunction(str(write(src.parent / 'shared', {'s.dll': 's'})), str(link))
    really_stat = os.stat

    def stat(path, *args, **kwargs):
        if os.path.basename(str(path)) == 'Shared' and kwargs.get('follow_symlinks', True):
            raise FileNotFoundError(2, 'The network path was not found', str(path), code)
        return really_stat(path, *args, **kwargs)
    monkeypatch.setattr(os, 'stat', stat)
    monkeypatch.setattr(source_install, '_link', lambda source, link: False)
    with pytest.raises(OSError):
        make_merged_copy(src, ven, root)
    assert not list(root.iterdir())


@pytest.mark.parametrize('last', ['a.dll', 'r.dll'])
def test_source_goes_away_while_copying(src, ven, root, monkeypatch, last):
    """Such as a network drive that is lost. It must not look like a complete copy."""
    write(src, {'runtimes/z.dll': 'source'})
    copyfile = shutil.copyfile

    def copy_then_lose(source, target, **kwargs):
        copyfile(source, target, **kwargs)
        if os.path.basename(str(source)) == last and src.exists():
            src.rename(src.parent / 'elsewhere')
    monkeypatch.setattr(source_install, '_link', lambda source, link: False)
    monkeypatch.setattr(source_install.shutil, 'copyfile', copy_then_lose)
    with pytest.raises(OSError):
        make_merged_copy(src, ven, root)
    assert not [p for p in root.iterdir()]


@pytest.mark.parametrize('inside', ['src', 'ven'])
def test_the_copies_cannot_be_inside_what_is_copied(src, ven, tmp_path, inside):
    before = snapshot(tmp_path)
    with pytest.raises(ValueError):
        make_merged_copy(src, ven, tmp_path / inside / 'copies')
    assert snapshot(tmp_path) == before


def test_a_veneer_without_its_program(src, ven, root):
    (ven / 'FlowMatters.Source.VeneerCmd.exe').unlink()
    with pytest.raises(FileNotFoundError, match='VeneerCmd'):
        make_merged_copy(src, ven, root)
    assert not root.exists()


def test_a_failure_part_way_leaves_nothing(src, ven, root, monkeypatch):
    before = snapshot(src)
    real, calls = source_install.shutil.copyfile, []

    def copyfile(a, b, **kwargs):
        calls.append(a)
        if len(calls) == 2:
            raise OSError('disk failure')
        return real(a, b, **kwargs)
    monkeypatch.setattr(source_install.shutil, 'copyfile', copyfile)
    with pytest.raises(OSError, match='disk failure'):
        make_merged_copy(src, ven, root)
    assert not list(root.iterdir()) and snapshot(src) == before


def test_little_space_stops_first(src, ven, root):
    with pytest.raises(NotEnoughSpace):
        make_merged_copy(src, ven, root, min_free=10**18)
    assert not list(root.iterdir())


def test_folders_are_copied_where_links_fail(src, ven, root, monkeypatch):
    import _winapi

    def fail(source, link):
        raise OSError('not supported')
    monkeypatch.setattr(_winapi, 'CreateJunction', fail)
    c = make_merged_copy(src, ven, root)
    assert (c.path / 'Plugins' / 'p.dll').exists() and not is_link(c.path / 'Plugins')


def test_a_link_that_cannot_be_used_is_replaced_by_a_copy(src, ven, root, monkeypatch):
    # As for a network folder: the link is made, but can't be opened
    real = os.listdir

    def listdir(path='.'):
        if is_link(path):
            raise OSError('unreachable')
        return real(path)
    monkeypatch.setattr(os, 'listdir', listdir)
    before = snapshot(src)
    c = make_merged_copy(src, ven, root)
    assert (c.path / 'Plugins' / 'p.dll').exists() and not is_link(c.path / 'Plugins')
    assert snapshot(src) == before


def test_first_run(src, ven, tmp_path):
    root = tmp_path / 'not' / 'yet'
    assert remove_leftover_copies(root) == 0
    c = make_merged_copy(src, ven, root)
    assert c.exe.exists()


def test_closing_while_a_file_is_in_use(src, ven, root):
    c = make_merged_copy(src, ven, root)
    with open(str(c.path / 'a.dll')):
        c.close()
        assert [p.name for p in c.path.iterdir()] == ['a.dll']
    assert remove_leftover_copies(root) == 1
    assert not list(root.iterdir())


def test_read_only_files_and_folders(src, ven, root):
    for path in (src / 'a.dll', src / 'runtimes', ven / 'Only', ven / 'both.dll'):
        subprocess.check_call(['attrib', '+R', str(path)])
    c = make_merged_copy(src, ven, root)
    c.close()
    assert not list(root.iterdir())


def test_downloaded_marks_are_not_copied(src, ven, root):
    for path in (src / 'a.dll', src / 'runtimes' / 'r.dll', ven / 'Only' / 'o.dll'):
        with open(str(path) + ':Zone.Identifier', 'w') as f:
            f.write('[ZoneTransfer]\nZoneId=3\n')
    c = make_merged_copy(src, ven, root)
    for name in ('a.dll', 'runtimes/r.dll', 'Only/o.dll'):
        assert (c.path / name).exists()
        with pytest.raises(OSError):
            open(str(c.path / name) + ':Zone.Identifier')


def test_awkward_source_path(tmp_path, ven):
    src = write(tmp_path / 'Source & 100% é', SOURCE)
    c = make_merged_copy(str(src), str(ven), str(tmp_path / 'Модель'))
    assert (c.path / 'Plugins' / 'p.dll').read_text() == 'source'
    c.close()
    assert (src / 'Plugins' / 'p.dll').exists()


def test_relative_paths(src, ven, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    c = make_merged_copy('src', 'ven', 'copies')
    assert c.exe.is_absolute() and (c.path / 'Plugins' / 'p.dll').read_text() == 'source'
