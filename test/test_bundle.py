'''Exporting a Source project's configuration for import into another system.

No Veneer is needed. The stub answers the individual property queries, and the tables are
built from those answers by veneer-py's own tabulation code, so that how values are paired
with model elements is tested too.
'''
import ast
import gzip
import json
import re
from datetime import datetime

import pandas as pd
import pytest

from veneer.bundle import BundleError, BundleExtractor
from veneer.server_side import VeneerNetworkElementActions
from veneer.utils import simplify_response

RAIN = 'rain'
DEFAULT = 'Default Input Set'


def _response(value):
    '''value as Veneer returns the result of a script.'''
    if isinstance(value, (list, tuple)):
        return {'__type': 'ListResponse', 'Value': [_response(v) for v in value]}
    return {'__type': 'SimpleResponse', 'Value': value}


def _safe(name):
    return name.replace('#', '').replace('/', '%2F').replace(':', '')


class Row:
    '''One model element: its names, model type and what is attached to its properties.'''

    def __init__(self, names, model, values=None, series=None, functions=None):
        self.names = names
        self.model = model
        self.values = values or {}
        self.series = series or {}        # input -> list of (data source, series)
        self.functions = functions or {}


class StubElements(VeneerNetworkElementActions):
    '''Real tabulation over canned answers to each property query.'''

    def __init__(self, stub, name_columns, rows):
        super().__init__(stub.model)
        self.stub = stub
        self.name_columns = name_columns
        self.rows = rows

    def _build_accessor(self, parameter=None, **kwargs):
        raise AssertionError('Queries are answered here, not by script')

    def enumerate_names(self, **kwargs):
        return (tuple(r.names) for r in self.rows)

    def _answers(self, table, prop, answer):
        '''One answer from each element whose model has prop, as Source's scripts give.'''
        if (table, prop) in self.stub.silent:
            return []
        return [answer(r) for r in self.rows
                if r.model is not None
                and prop.split('.')[0] in self.stub.model.find_properties(r.model)]

    def get_param_values(self, parameter, by_name=False, skip_nulls=True, **kwargs):
        if parameter == 'GetType().FullName':
            return [r.model for r in self.rows if not (skip_nulls and r.model is None)]
        return self._answers(self.stub.tabulating, parameter,
                             lambda r: r.values.get(parameter, 0.5))

    def get_data_sources(self, parameter, by_name=False, input_set=None, **kwargs):
        # An unknown input set, or none, silently means the default one
        used = input_set if input_set in self.stub.input_sets else self.stub.input_sets[0]

        def path(row):
            fed_by = row.series.get(parameter)
            if not fed_by:
                return ''
            source, series = fed_by[0]    # Veneer reports only the first
            return '/dataSources/%s/%s/%s' % (self.stub.folders.get(source, source), used, _safe(series))
        result = self._answers('inputs', parameter, path)
        return result + [''] * self.stub.extra_values.get(parameter, 0)

    def get_functions(self, parameter, by_name=False, **kwargs):
        self.stub.check('get_functions')
        return self._answers('functions', parameter, lambda r: r.functions.get(parameter, '').split(',')[0])

    def tabulate_parameters(self, *args, **kwargs):
        self.stub.check('tabulate_parameters')
        self.stub.tabulating = 'parameter values'
        return super().tabulate_parameters(*args, **kwargs)

    def tabulate_input_values(self, *args, **kwargs):
        self.stub.check('tabulate_input_values')
        self.stub.tabulating = 'input values'
        return super().tabulate_input_values(*args, **kwargs)

    def tabulate_inputs(self, *args, **kwargs):
        self.stub.check('tabulate_inputs')
        return super().tabulate_inputs(*args, **kwargs)


class StubUnits:
    def __init__(self, stub):
        self.stub = stub

    def enumerate_names(self):
        return ((c, fu) for c, fu, _ in self.stub.areas)

    def get_param_values(self, parameter):
        assert parameter == 'areaInSquareMeters'
        return [a for _, _, a in self.stub.areas]


class Namespace:
    pass


class StubModel:
    def __init__(self, stub):
        self.stub = stub
        self.types = {
            'M': {'inputs': ['pet', 'rainfall'], 'parameters': ['k']},
            'Bare': {'inputs': [], 'parameters': ['c']},
            'R': {'inputs': ['link.RainFall'], 'parameters': ['link.Length', 'x']},
            'T': {'inputs': [], 'parameters': []},
        }
        self.scripts = []

    def find_inputs(self, model_type):
        return list(self.types[model_type]['inputs'])

    def find_parameters(self, model_type):
        return list(self.types[model_type]['parameters'])

    def find_properties(self, model_type):
        names = self.find_inputs(model_type) + self.find_parameters(model_type)
        return {n.split('.')[0]: 'Double' for n in names}

    def expand_model(self, model_type):
        return model_type

    def get_constituents(self):
        return ['TSS']

    def get_constituent_sources(self):
        return self.stub.constituent_sources

    def simplify_response(self, response):
        return simplify_response(response)

    def get(self, expression):
        config = 'scenario.CurrentConfiguration.'
        return {
            'scenario.Name': 'Scenario 1',
            'scenario.Network.DefaultInputSet.Name': self.stub.input_sets[0],
            config + 'StartDate.ToString("yyyy-MM-dd")': '2007-01-01',
            config + 'EndDate.ToString("yyyy-MM-dd")': '2007-01-03',
            config + 'TimeStep.Name': 'Daily',
            config + 'TimeStep.GetTimeSpan().TotalSeconds': 86400.0,
        }[expression]

    def _init_script(self, namespace=None):
        return ''

    def _safe_run(self, script):
        self.scripts.append(script)
        result = None
        if 'Usages' in script:
            uses = list(self.stub.other_uses)
            for kind, rows in (('runoff', self.stub.runoff), ('routing', self.stub.links)):
                for position, row in enumerate(rows):
                    def use(what, prop, name, same=True):
                        # A link's own properties are reached through its routing model
                        owner = 'link' if prop.startswith('link.') else kind
                        return [what, owner, position, ' / '.join(row.names), prop.split('.')[-1], name, same]
                    uses += [use('time series', prop, '%s/%s' % fed_by, fed_by not in self.stub.mismatched)
                             for prop, series in row.series.items() for fed_by in series]
                    uses += [use('function', prop, name)
                             for prop, names in row.functions.items() for name in names.split(',')]
            result = _response(uses)
        elif 'UnaccountedDifferenceMode' in script:
            result = _response(self.stub.gauges)
        elif 'InputSets' in script:
            result = _response(self.stub.input_sets)
        return {'Exception': None, 'Response': result}


class StubVeneer:
    double_escape_slashes = True
    user = 'STUB_USER'

    def __init__(self):
        self.network_json = {'type': 'FeatureCollection', 'features': [
            {'id': '/network/link/0', 'type': 'Feature', 'geometry': None,
             'properties': {'name': 'link 1', 'feature_type': 'link',
                            'from_node': '/network/nodes/0', 'to_node': '/network/nodes/1'}}]}
        self.input_sets = [DEFAULT]
        self.selected = DEFAULT
        self.sets_without_data = []
        self.constituent_sources = ['Default']
        self.areas = [('A', 'Forest', 4e6), ('B', 'Forest', 5e6)]
        fed = {'rainfall': [(RAIN, 'rain')], 'pet': [(RAIN, 'rain')]}
        self.runoff = [
            Row(('A', 'Forest'), 'M', {'k': 1.0}, dict(fed), {'k': '$f'}),
            Row(('B', 'Forest'), 'M', {'k': 2.0}, dict(fed))]
        self.links = [Row(('link 1',), 'R')]
        self.generation = [Row(('A', 'Forest', 'TSS', 'Default'), None)]
        self.transport = [Row(('link 1', 'TSS'), 'T')]
        self.series = {RAIN: {'rain': [1.0, 2.5, 3.0]}}
        self.no_data_value = -9999
        self.folders = {}
        self.silent = set()
        self.extra_values = {}
        self.mismatched = set()
        self.other_uses = []
        self.gauges = []                  # [position, name, mode as text]
        self.failing = set()
        self.tabulating = None
        self.series_requests = []

        self.model = StubModel(self)
        self.model.simulation = Namespace()
        self.model.simulation.current_input_set = lambda: self.selected
        self.model.catchment = Namespace()
        self.model.catchment.get_functional_unit_types = lambda: [fu for _, fu, _ in self.areas]
        self.model.catchment.functional_units = StubUnits(self)
        self.model.catchment.runoff = StubElements(
            self, ['Catchment', 'Functional Unit'], self.runoff)
        self.model.catchment.generation = StubElements(
            self, ['Catchment', 'Functional Unit', 'Constituent', 'ConstituentSource'], self.generation)
        self.model.link = Namespace()
        self.model.link.routing = StubElements(self, ['NetworkElement'], self.links)
        self.model.link.constituents = StubElements(self, ['Link', 'Constituent'], self.transport)

    # --- What tests change

    def fail(self, query):
        self.failing.add(query)

    def check(self, query):
        if query in self.failing:
            raise Exception('Source said no')

    def return_nothing_for(self, table, prop):
        if table == 'parameter values':
            self.model.types['M']['parameters'].append(prop)
        self.silent.add((table, prop))

    def move_source(self, name, folder_path):
        self.folders[name] = folder_path

    def add_node(self, name, icon):
        self.network_json['features'].append(
            {'id': '/network/nodes/9', 'type': 'Feature', 'geometry': None,
             'properties': {'name': name, 'feature_type': 'node', 'icon': icon}})

    # --- Veneer

    def retrieve_json(self, url):
        assert url == '/network'
        return self.network_json

    def retrieve_csv(self, url, **kwargs):
        raise AssertionError('%s should not be used' % url)

    def data_sources(self):
        def details(series):
            return [{'Name': n, 'TimeSeries': {
                'Name': n, 'Units': 'mm', 'TimeStep': 'Daily', 'NoDataValue': self.no_data_value,
                'StartDate': '01/01/2007 00:00:00', 'EndDate': '01/03/2007 00:00:00'}} for n in series]
        return [{
            'id': '/dataSources/' + self.folders.get(name, name), 'Name': name,
            'Items': [{'Name': s, 'InputSets': [s], 'Details': details(series),
                       'Filename': 'C:\\Users\\%s\\%s.csv' % (self.user, name)}
                      for s in self.input_sets if s not in self.sets_without_data]
        } for name, series in self.series.items()]

    def data_source_item(self, source, name=None, input_set='__all__'):
        self.series_requests.append((source, name, input_set))
        by_url = {_safe(self.folders.get(n, n).replace('%', '%2525')).replace('%2F', '%252F'): n
                  for n in self.series}
        series = {_safe(n): v for n, v in self.series[by_url[source]].items()}
        index = [datetime(2007, 1, d) for d in (1, 2, 3)]
        wanted = name.replace('%2525', '%').replace('%3F', '?')
        df = pd.DataFrame({name: series[wanted]}, index=index)
        df.attrs['units'] = {name: 'mm'}
        return df


@pytest.fixture
def stub():
    return StubVeneer()


def extract(stub, dest):
    BundleExtractor(stub, str(dest)).extract_source_config()


def read(folder, name, **kwargs):
    return pd.read_csv(folder / (name + '.csv.gz'), index_col=0, **kwargs)


def test_network_is_written_as_returned(stub, tmp_path):
    extract(stub, tmp_path)
    assert json.loads((tmp_path/'network.json').read_text()) == stub.network_json


def test_units_and_constituents_are_listed(stub, tmp_path):
    extract(stub, tmp_path)
    assert json.loads((tmp_path/'fus.json').read_text()) == ['Forest']
    assert json.loads((tmp_path/'constituents.json').read_text()) == ['TSS']


def test_assurance_rules_are_reset(stub, tmp_path):
    extract(stub, tmp_path)
    assert 'scenario.Network.ResetAssuranceManager()' in stub.model.scripts


def test_fu_areas_do_not_use_tables_endpoint(stub, tmp_path):
    extract(stub, tmp_path)          # stub.retrieve_csv raises if called
    df = pd.read_csv(tmp_path/'fu_areas.csv.gz', index_col=0)
    assert df.index.name == 'Catchment' and df.loc['A', 'Forest'] == 4e6


def test_fu_areas_have_a_column_for_each_unit(stub, tmp_path):
    stub.areas = [('B', 'Forest', 5e6), ('B', 'Crop', 0.0), ('A', 'Forest', 4e6)]
    extract(stub, tmp_path)
    df = read(tmp_path, 'fu_areas')
    assert df.loc['B'].to_dict() == {'Crop': 0.0, 'Forest': 5e6}
    assert pd.isna(df.loc['A', 'Crop'])


def test_repeated_catchment_and_unit_stops_the_export(stub, tmp_path):
    stub.areas.append(('A', 'Forest', 1.0))
    with pytest.raises(BundleError, match='areas'):
        extract(stub, tmp_path)


def test_unpaired_areas_stop_the_export(stub, tmp_path):
    stub.model.catchment.functional_units.get_param_values = lambda parameter: [1.0]
    with pytest.raises(BundleError, match='areaInSquareMeters'):
        extract(stub, tmp_path)


def test_more_than_one_constituent_source_stops_the_export(stub, tmp_path):
    stub.constituent_sources = ['Default', 'Other']
    with pytest.raises(BundleError, match='constituent source'):
        extract(stub, tmp_path)


def test_expected_files_are_written(stub, tmp_path):
    extract(stub, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        'network.json', 'fus.json', 'constituents.json', 'run_config.json', 'input_series.json'} | {
        n + '.csv.gz' for n in (
            'fu_areas', 'input_series', 'runoff_models', 'cgmodels', 'routing_models', 'transportmodels',
            'rr-M', 'rri-M', 'rr-inputs-M', 'rr-functions-M',
            'fr-R', 'fri-R', 'fr-inputs-R', 'fr-functions-R', 'cr-T', 'cri-T')}


def test_model_and_value_tables(stub, tmp_path):
    extract(stub, tmp_path)
    assert list(read(tmp_path, 'runoff_models')['model']) == ['M', 'M']
    assert list(read(tmp_path, 'rr-M')['k']) == [1.0, 2.0]
    assert list(read(tmp_path, 'rri-M')['rainfall']) == [0.5, 0.5]
    assert list(read(tmp_path, 'fr-R').columns) == ['NetworkElement', 'link.Length', 'x']
    assert list(read(tmp_path, 'fr-inputs-R').columns) == ['NetworkElement', 'link.RainFall']


def test_inputs_table_names_the_series_source_uses(stub, tmp_path):
    extract(stub, tmp_path)          # stub feeds the rain series to pet as well
    df = pd.read_csv(tmp_path/'rr-inputs-M.csv.gz', index_col=0)
    assert set(df['pet']) == {'/dataSources/rain/Default Input Set/rain'}


def test_link_input_series_are_named_but_not_fetched(stub, tmp_path):
    stub.series['evap'] = {'evap': [1.0, 1.0, 1.0]}
    stub.links[0].series['link.RainFall'] = [('evap', 'evap')]
    extract(stub, tmp_path)
    assert list(read(tmp_path, 'fr-inputs-R')['link.RainFall']) == ['/dataSources/evap/Default Input Set/evap']
    assert stub.series_requests == [('rain', 'rain', DEFAULT)]


@pytest.mark.parametrize('rows, prop, element, name', [
    ('runoff', 'k', 'A / Forest', 'k'),
    ('links', 'link.Flux', 'link 1', 'Flux'),
    ('links', 'x', 'link 1', 'x')])
def test_a_series_no_inputs_table_covers_stops_the_export(stub, tmp_path, rows, prop, element, name):
    row = getattr(stub, rows)[0]
    row.series = dict(row.series, **{prop: [(RAIN, 'rain')]})
    with pytest.raises(BundleError, match='%s of %s.*rain/rain' % (name, element)):
        extract(stub, tmp_path)


@pytest.mark.parametrize('rows, prop, element, name', [
    ('runoff', 'store', 'B / Forest', 'store'),
    ('links', 'link.Flux', 'link 1', 'Flux'),
    ('links', 'y', 'link 1', 'y')])
def test_a_function_no_table_covers_stops_the_export(stub, tmp_path, rows, prop, element, name):
    getattr(stub, rows)[-1].functions = {prop: '$g'}
    with pytest.raises(BundleError, match='%s of %s.*function \\$g' % (name, element)):
        extract(stub, tmp_path)


def test_functions_the_tables_cover_are_exported(stub, tmp_path):
    stub.links[0].functions = {'link.RainFall': '$rain', 'x': '$x'}
    extract(stub, tmp_path)
    df = read(tmp_path, 'fr-functions-R')
    assert list(df['link.RainFall']) == ['$rain'] and list(df['x']) == ['$x']


def test_several_functions_on_one_property_stop_the_export(stub, tmp_path):
    stub.runoff[1].functions = {'k': '$f,$g'}      # Source names only one
    with pytest.raises(BundleError, match='k of B / Forest.*\\$f.*\\$g'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('what, name', [('time series', 'rain/rain'), ('function', '$g')])
def test_a_use_on_any_other_object_stops_the_export(stub, tmp_path, what, name):
    stub.other_uses = [[what, 'other', -1, 'node Weir', 'Level', name, True]]
    with pytest.raises(BundleError) as e:
        extract(stub, tmp_path)
    assert 'Level of node Weir' in str(e.value) and '%s %s' % (what, name) in str(e.value)


def _gauge_use(position, name, prop='GaugingFlow', what='time series', used='flows/obs'):
    return [what, 'gauge', position, 'node ' + name, prop, used, True]


def test_observations_on_a_gauge_are_left_out_with_a_warning(stub, tmp_path, caplog):
    stub.gauges = [[2, 'Weir', 'False'], [5, 'Bridge', 'False']]
    stub.other_uses = [_gauge_use(2, 'Weir')]
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    message, = [r.getMessage() for r in caplog.records]
    assert 'Weir' in message and 'flows/obs' in message and 'not exported' in message
    assert (tmp_path/'run_config.json').exists()


def test_a_gauge_without_observations_needs_no_warning(stub, tmp_path, caplog):
    stub.gauges = [[2, 'Weir', 'False']]
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    assert not caplog.records


@pytest.mark.parametrize('observed', [True, False])
def test_gauges_that_adjust_flow_stop_the_export(stub, tmp_path, observed):
    stub.gauges = [[2, 'Weir', 'True'], [5, 'Bridge', 'False'], [7, 'Ford', 'True']]
    if observed:
        stub.other_uses = [_gauge_use(2, 'Weir')]
    with pytest.raises(BundleError, match='adjusts flow to match observations') as e:
        extract(stub, tmp_path)
    assert 'Weir' in str(e.value) and 'Ford' in str(e.value) and 'Bridge' not in str(e.value)


@pytest.mark.parametrize('mode', ['', 'Sometimes', None])
def test_a_gauge_whose_mode_is_unknown_stops_the_export(stub, tmp_path, mode):
    stub.gauges = [[2, 'Weir', mode]]
    with pytest.raises(BundleError, match='gauge Weir.*UnaccountedDifferenceMode'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('prop, what', [('UnaccountedDifference', 'time series'), ('GaugingFlow', 'function')])
def test_anything_else_on_a_gauge_stops_the_export(stub, tmp_path, prop, what):
    stub.gauges = [[2, 'Weir', 'False']]
    stub.other_uses = [_gauge_use(2, 'Weir', prop, what)]
    with pytest.raises(BundleError, match=prop + ' of node Weir'):
        extract(stub, tmp_path)


def test_observations_on_a_gauge_that_was_not_checked_stop_the_export(stub, tmp_path):
    stub.gauges = [[5, 'Weir', 'False']]       # another gauge of the same name
    stub.other_uses = [_gauge_use(2, 'Weir')]
    with pytest.raises(BundleError, match='GaugingFlow of node Weir'):
        extract(stub, tmp_path)


def test_every_use_that_cannot_be_exported_is_listed(stub, tmp_path):
    stub.other_uses = [
        ['time series', 'other', -1, 'node Gauge', 'GaugingFlow', 'rain/rain', True],
        ['function', 'other', -1, 'catchment A', 'area', '$g', True],
        ['function', 'other', -1, 'catchment A', 'area', '$g', True]]
    stub.runoff[0].series['k'] = [(RAIN, 'rain')]
    stub.runoff[1].functions = {'store': '$h'}
    stub.links[0].series = {'link.RainFall': [(RAIN, 'rain'), ('gauge', 'other')]}
    with pytest.raises(BundleError) as e:
        extract(stub, tmp_path)
    for text in ('GaugingFlow of node Gauge', 'area of catchment A', 'k of A / Forest',
                 'store of B / Forest', 'RainFall of link 1', 'gauge/other'):
        assert text in str(e.value)
    assert stub.series_requests == []


def test_a_link_series_is_not_covered_by_another_links(stub, tmp_path):
    # Two links of one name, whose routing types differ in the inputs veneer-py knows of
    fed = {'link.RainFall': [(RAIN, 'rain')]}
    stub.model.types['Straight'] = {'inputs': [], 'parameters': ['link.Length']}
    stub.links.append(Row(('link 1',), 'Straight', series=fed))
    stub.links[0].series = dict(fed)
    with pytest.raises(BundleError, match='RainFall of link 1.*not listed'):
        extract(stub, tmp_path)


def test_each_series_is_fetched_once(stub, tmp_path):
    extract(stub, tmp_path)
    assert stub.series_requests == [('rain', 'rain', 'Default Input Set')]
    df = read(tmp_path, 'input_series')
    assert list(df.index) == ['2007-01-01', '2007-01-02', '2007-01-03']
    assert df.to_dict('list') == {'/dataSources/rain/Default Input Set/rain': [1.0, 2.5, 3.0]}


def test_the_selected_input_set_is_used(stub, tmp_path):
    stub.input_sets = ['Default Input Set', 'Dry']; stub.selected = 'Dry'
    extract(stub, tmp_path)
    df = pd.read_csv(tmp_path/'rr-inputs-M.csv.gz', index_col=0)
    assert set(df['rainfall']) == {'/dataSources/rain/Dry/rain'}
    assert stub.series_requests == [('rain', 'rain', 'Dry')]
    assert json.loads((tmp_path/'run_config.json').read_text())['input_set'] == 'Dry'


def test_the_default_input_set_is_recorded_when_none_is_selected(stub, tmp_path):
    stub.input_sets = ['Base', 'Dry']; stub.selected = None
    extract(stub, tmp_path)
    assert json.loads((tmp_path/'run_config.json').read_text())['input_set'] == 'Base'
    assert set(read(tmp_path, 'rr-inputs-M')['pet']) == {'/dataSources/rain/Base/rain'}


@pytest.mark.parametrize('names', [['Dry', 'Dry'], ['Dry', 'Dry#']])
def test_input_sets_veneer_cannot_tell_apart_stop_the_export(stub, tmp_path, names):
    stub.input_sets = names; stub.selected = names[1]
    with pytest.raises(BundleError, match='2 input sets.*Dry'):
        extract(stub, tmp_path)


def test_input_set_name_with_special_characters(stub, tmp_path):
    name = 'Ann\'s "50%" wet/dry #2'
    stub.input_sets = [DEFAULT, name]; stub.selected = name
    extract(stub, tmp_path)
    assert stub.series_requests == [('rain', 'rain', 'Ann\'s "50%2525" wet%25252Fdry 2')]
    script = next(s for s in stub.model.scripts if 'Usages' in s)
    assert ast.literal_eval(re.search(r's\.Name == (.*)\]\[0\]', script).group(1)) == name
    assert set(read(tmp_path, 'rr-inputs-M')['pet']) == {'/dataSources/rain/%s/rain' % name}
    assert json.loads((tmp_path/'run_config.json').read_text())['input_set'] == name


def test_series_from_another_input_set_stop_the_export(stub, tmp_path):
    stub.selected = 'Gone'           # Veneer answers with the default set's paths
    with pytest.raises(BundleError, match='Gone'):
        extract(stub, tmp_path)


def test_data_source_without_the_selected_input_set_stops_the_export(stub, tmp_path):
    stub.input_sets = [DEFAULT, 'Dry']; stub.selected = 'Dry'; stub.sets_without_data = ['Dry']
    with pytest.raises(BundleError, match='rain.*Dry'):
        extract(stub, tmp_path)


def test_a_series_that_cannot_be_fetched_stops_the_export(stub, tmp_path):
    def not_found(*args, **kwargs):
        raise Exception('404')
    stub.data_source_item = not_found
    with pytest.raises(BundleError, match='rain.*Default Input Set'):
        extract(stub, tmp_path)


def test_a_series_unlike_its_summary_stops_the_export(stub, tmp_path):
    fetch = stub.data_source_item
    stub.data_source_item = lambda *args, **kwargs: fetch(*args, **kwargs).iloc[:2]
    with pytest.raises(BundleError, match='/dataSources/rain/Default Input Set/rain'):
        extract(stub, tmp_path)


def test_an_empty_series_stops_the_export(stub, tmp_path):
    fetch = stub.data_source_item
    stub.data_source_item = lambda *args, **kwargs: fetch(*args, **kwargs).iloc[:0]
    with pytest.raises(BundleError, match='/dataSources/rain/Default Input Set/rain'):
        extract(stub, tmp_path)


def test_percent_in_a_data_source_name_is_escaped(stub, tmp_path):
    stub.move_source('rain', '50% wet/rain'); extract(stub, tmp_path)
    assert stub.series_requests == [('50%2525 wet%252Frain', 'rain', DEFAULT)]


def test_foldered_data_source(stub, tmp_path):
    stub.move_source('rain', 'Climate/rain'); extract(stub, tmp_path)
    assert stub.series_requests == [('Climate%252Frain', 'rain', 'Default Input Set')]
    assert '/dataSources/Climate/rain/Default Input Set/rain' in json.loads(
        (tmp_path/'input_series.json').read_text())


def test_foldered_data_source_without_double_escaping(stub, tmp_path):
    stub.move_source('rain', 'Climate/rain'); stub.double_escape_slashes = False
    requested = []

    def item(source, name, input_set):
        requested.append(source)
        raise Exception('404')
    stub.data_source_item = item
    with pytest.raises(BundleError):
        extract(stub, tmp_path)
    assert requested == ['Climate%2Frain']


def test_series_names_are_matched_as_veneer_writes_them(stub, tmp_path):
    stub.series = {RAIN: {'Site #1: rain': [1.0, 2.0, 3.0]}}
    for row in stub.runoff:
        row.series = {'pet': [(RAIN, 'Site #1: rain')]}
    extract(stub, tmp_path)
    assert list(read(tmp_path, 'input_series').columns) == ['/dataSources/rain/Default Input Set/Site 1 rain']


def test_series_names_are_escaped_for_the_url(stub, tmp_path):
    stub.series = {RAIN: {'P/E: wet?': [1.0, 2.0, 3.0]}}
    for row in stub.runoff:
        row.series = {'pet': [(RAIN, 'P/E: wet?')]}
    extract(stub, tmp_path)
    assert stub.series_requests == [('rain', 'P%25252FE wet%3F', DEFAULT)]
    assert list(read(tmp_path, 'input_series').columns) == ['/dataSources/rain/Default Input Set/P%2FE wet?']


def test_series_names_veneer_cannot_tell_apart_stop_the_export(stub, tmp_path):
    stub.series[RAIN]['ra:in'] = [9.0, 9.0, 9.0]
    with pytest.raises(BundleError, match='/dataSources/rain/Default Input Set/rain'):
        extract(stub, tmp_path)


def test_a_name_that_leads_to_another_column_stops_the_export(stub, tmp_path):
    # Source reports that it runs with a different column from the one Veneer finds by name
    stub.mismatched = {(RAIN, 'rain')}
    with pytest.raises(BundleError, match='rain/rain'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('table', ['inputs', 'functions', 'parameter values', 'input values'])
def test_a_property_that_silently_returns_nothing_stops_the_export(stub, tmp_path, table):
    stub.return_nothing_for(table, 'pet')
    with pytest.raises(BundleError, match='pet') as e:
        extract(stub, tmp_path)
    assert 'M' in str(e.value)


def test_a_table_without_one_of_its_properties_stops_the_export(stub, tmp_path):
    runoff = stub.model.catchment.runoff
    runoff.tabulate_inputs = lambda **kwargs: {
        'M': pd.DataFrame({'Catchment': ['A', 'B'], 'Functional Unit': 'Forest', 'rainfall': ''})}
    with pytest.raises(BundleError, match='M.*pet'):
        extract(stub, tmp_path)


def test_a_table_without_one_of_its_elements_stops_the_export(stub, tmp_path):
    runoff = stub.model.catchment.runoff
    runoff.tabulate_inputs = lambda **kwargs: {
        'M': pd.DataFrame({'Catchment': ['A'], 'Functional Unit': 'Forest', 'rainfall': '', 'pet': ''})}
    with pytest.raises(BundleError, match='M.*1 row'):
        extract(stub, tmp_path)


def test_several_model_types_each_get_their_own_values(stub, tmp_path):
    stub.runoff.insert(1, Row(('A', 'Crop'), 'Bare', {'c': 7.0}))
    extract(stub, tmp_path)
    assert list(read(tmp_path, 'rr-Bare')['c']) == [7.0]
    df = read(tmp_path, 'rr-M')
    assert list(zip(df['Catchment'], df['k'])) == [('A', 1.0), ('B', 2.0)]


def test_values_that_cannot_be_paired_with_models_stop_the_export(stub, tmp_path):
    # eg a second model type with a private member of the same name, which Veneer also finds
    stub.runoff.insert(0, Row(('A', 'Crop'), 'Bare'))
    stub.extra_values = {'pet': 1}
    with pytest.raises(BundleError, match='pet'):
        extract(stub, tmp_path)


def test_input_fed_by_several_series_stops_the_export(stub, tmp_path):
    stub.series['gauge'] = {'other': [0.0, 0.0, 0.0]}
    stub.runoff[1].series['pet'] = [(RAIN, 'rain'), ('gauge', 'other')]
    with pytest.raises(BundleError, match='pet') as e:
        extract(stub, tmp_path)
    for text in ('B / Forest', 'rain/rain', 'gauge/other'):
        assert text in str(e.value)


def test_model_without_inputs_still_gets_every_table(stub, tmp_path):
    for row in stub.runoff:
        row.model, row.series, row.functions = 'Bare', {}, {}
    extract(stub, tmp_path)
    ids = ['Catchment', 'Functional Unit']
    assert list(read(tmp_path, 'rri-Bare').columns) == ids
    assert list(read(tmp_path, 'rr-inputs-Bare').columns) == ids
    assert list(read(tmp_path, 'rr-functions-Bare').columns) == ids + ['c']
    assert list(read(tmp_path, 'rri-Bare')['Catchment']) == ['A', 'B']


def test_no_series_attached_still_writes_both_series_files(stub, tmp_path):
    for row in stub.runoff:
        row.series = {}
    extract(stub, tmp_path)
    assert list(read(tmp_path, 'input_series').columns) == []
    assert json.loads((tmp_path/'input_series.json').read_text()) == {}
    assert read(tmp_path, 'rr-inputs-M')['pet'].isna().all()


def test_unit_without_a_runoff_model_is_a_blank_row(stub, tmp_path):
    stub.runoff.insert(1, Row(('A', 'Water'), None))
    extract(stub, tmp_path)
    df = read(tmp_path, 'runoff_models')
    assert list(df['Functional Unit']) == ['Forest', 'Water', 'Forest']
    assert list(df['model'].isna()) == [False, True, False]
    df = read(tmp_path, 'rr-M')
    assert list(zip(df['Catchment'], df['k'])) == [('A', 1.0), ('B', 2.0)]


def test_generation_rows_without_a_model_are_kept_blank(stub, tmp_path):
    stub.generation.append(Row(('B', 'Forest', 'TSS', 'Default'), 'Bare', {'c': 3.0}))
    extract(stub, tmp_path)
    df = read(tmp_path, 'cgmodels')
    assert list(df['Catchment']) == ['A', 'B'] and list(df['model'].isna()) == [True, False]
    assert sorted(p.name for p in tmp_path.glob('cg*-*')) == ['cg-Bare.csv.gz', 'cgi-Bare.csv.gz']
    assert list(read(tmp_path, 'cg-Bare')['c']) == [3.0]


def test_no_constituents_still_writes_the_model_tables(stub, tmp_path):
    stub.generation.clear(); stub.transport.clear()
    extract(stub, tmp_path)
    assert list(read(tmp_path, 'cgmodels').columns) == [
        'Catchment', 'Functional Unit', 'Constituent', 'ConstituentSource', 'model']
    assert list(read(tmp_path, 'transportmodels').columns) == ['Link', 'Constituent', 'model']


def test_same_item_name_in_two_sources_keeps_two_columns(stub, tmp_path):
    stub.series['evap'] = {'rain': [7.0, 8.0, 9.0]}
    for row in stub.runoff:
        row.series['pet'] = [('evap', 'rain')]
    extract(stub, tmp_path)
    assert read(tmp_path, 'input_series').to_dict('list') == {
        '/dataSources/evap/Default Input Set/rain': [7.0, 8.0, 9.0],
        '/dataSources/rain/Default Input Set/rain': [1.0, 2.5, 3.0]}


def test_series_metadata_has_units_and_no_file_paths(stub, tmp_path):
    extract(stub, tmp_path)
    meta = json.loads((tmp_path/'input_series.json').read_text())
    assert meta['/dataSources/rain/Default Input Set/rain'] == {
        'units': 'mm', 'start': '2007-01-01', 'end': '2007-01-03',
        'time_step': 'Daily', 'no_data_value': -9999}
    for p in tmp_path.iterdir():
        data = gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes()
        assert b'C:\\' not in data and stub.user.encode() not in data


def test_no_data_value_may_be_null(stub, tmp_path):
    stub.no_data_value = None
    extract(stub, tmp_path)
    meta = json.loads((tmp_path/'input_series.json').read_text())
    assert meta['/dataSources/rain/Default Input Set/rain']['no_data_value'] is None


def test_functions_cover_parameters_and_inputs(stub, tmp_path):
    extract(stub, tmp_path)          # stub: $f drives parameter k in catchment A
    df = pd.read_csv(tmp_path/'rr-functions-M.csv.gz', index_col=0, keep_default_na=False)
    assert list(df.loc[df.Catchment == 'A', 'k']) == ['$f'] and 'pet' in df.columns
    assert list(df.loc[df.Catchment == 'B', 'k']) == ['']


def test_run_config(stub, tmp_path):
    extract(stub, tmp_path)
    assert json.loads((tmp_path/'run_config.json').read_text()) == {
        'scenario': 'Scenario 1', 'input_set': 'Default Input Set',
        'start_date': '2007-01-01', 'end_date': '2007-01-03',
        'time_step': 'Daily', 'timestep_seconds': 86400}


@pytest.mark.parametrize('query', ['tabulate_input_values', 'tabulate_inputs', 'get_functions'])
def test_a_failed_query_stops_the_export(stub, tmp_path, query):
    stub.fail(query)
    with pytest.raises(BundleError, match=query):
        extract(stub, tmp_path)


def test_unsupported_nodes_do_not_stop_the_export(stub, tmp_path):
    stub.add_node('Dam', icon='/resources/StorageNodeModel')
    extract(stub, tmp_path)          # reported by the importer from network.json
    assert 'Dam' in (tmp_path/'network.json').read_text()
