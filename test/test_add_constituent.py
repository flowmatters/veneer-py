"""Unit tests for the script v.model.add_constituent sends.

Each node's constituent recorder (its 'Constituents' recording element) lists
the constituents the model had when the recorder last rebuilt itself. It
rebuilds when the network raises ConstituentsChanged, as Source's own
constituents dialog does when its changes are applied. Without that, a new
constituent could not be recorded at nodes: a selector such as
Constituents@<name>@Downstream Flow Mass silently matched nothing there.
"""
from veneer.server_side import VeneerIronPython

REFRESH = 'scenario.Network.OnConstituentChanged()'


class FakeVeneer:
    '''Records each script instead of sending it to Source.'''
    def __init__(self):
        self.scripts = []

    def run_server_side_script(self, script, run_async=False):
        self.scripts.append(script)
        return {'Exception': None, 'Response': None,
                'StandardOut': '', 'StandardError': ''}


def add_constituent_script(name='ConstituentA'):
    fake = FakeVeneer()
    VeneerIronPython(fake).add_constituent(name)
    assert len(fake.scripts) == 1
    return fake.scripts[0]


def test_the_script_compiles():
    compile(add_constituent_script(), '<generated>', 'exec')


def test_the_constituent_recorders_are_rebuilt_after_the_constituent_is_added():
    lines = add_constituent_script().splitlines()
    assert REFRESH in lines, 'not raised at the top level of the script'
    added = next(i for i, line in enumerate(lines) if 'theList.Add(c)' in line)
    assert lines.index(REFRESH) > added


def test_they_are_rebuilt_even_when_the_constituent_already_exists():
    """So a constituent added by an older veneer-py becomes recordable too.
    Rebuilding keeps what the recorders already record."""
    lines = add_constituent_script().splitlines()
    assert not lines[lines.index(REFRESH)].startswith(' ')
