'''Exporting a Source project's configuration for import into another system.

No Veneer is needed. The stub answers the individual property queries, and the tables are
built from those answers by veneer-py's own tabulation code, so that how values are paired
with model elements is tested too.
'''
import ast
import errno
import gzip
import hashlib
import io
import json
import logging
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import pytest

import veneer
import veneer.bundle
import veneer.bundle_scripts
from veneer.bundle import BundleError, BundleExtractor, main
from veneer.general import VeneerHTTPError
from veneer.server_side import VeneerNetworkElementActions
from veneer.source_process import SourceStartError
from veneer.utils import simplify_response

RAIN = 'rain'
DEFAULT = 'Default Input Set'
# How dates are asked for: a format alone would use the calendar of the computer's locale
INVARIANT = '.ToString("yyyy-MM-dd", System.Globalization.CultureInfo.InvariantCulture)'


def _response(value):
    '''value as Veneer returns the result of a script.'''
    if isinstance(value, (list, tuple)):
        return {'__type': 'ListResponse', 'Value': [_response(v) for v in value]}
    if isinstance(value, dict):
        return {'__type': 'DictResponse', 'Entries': [
            {'Key': _response(k), 'Value': _response(v)} for k, v in value.items()]}
    return {'__type': 'SimpleResponse', 'Value': value}


def _safe(name):
    return name.replace('#', '').replace('/', '%2F').replace(':', '')


# Methods that scripts call only to look something up
LOOKUPS = {'add', 'append', 'endswith', 'insert', 'join', 'lower', 'replace', 'rsplit', 'splitlines', 'startswith', 'strip',
           'Exists', 'GetCustomAttributes', 'GetField', 'GetInputSetItem', 'GetInstructions', 'GetInterfaces', 'GetMember', 'GetName', 'GetRSScenarios',
           'GetTimeSpan', 'GetType', 'GetUsedTimeSeries', 'GetValue', 'IsDefined', 'SmallerTimeStep'}


def _changes_the_project(script):
    '''Whether a script sets anything on an object, or calls a method not known to be a lookup.'''
    nodes = list(ast.walk(ast.parse(script)))
    called = [n.func.value if isinstance(n.func, ast.Subscript) else n.func for n in nodes if isinstance(n, ast.Call)]
    return any(isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load) for n in nodes) or any(
        isinstance(f, ast.Attribute) and f.attr not in LOOKUPS for f in called)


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
        if self.rows is self.stub.links:
            # As VeneerNetworkElementActions does: a link's name is a value like any other, asked for by
            # way of its routing. The names of the other elements don't go through their models
            return [(n,) for n in self.get_param_values('link.DisplayName')]
        return (tuple(r.names) for r in self.rows)

    def _answers(self, table, prop, answer):
        '''An answer for each element, as (the element, whether it has a value, the value).'''
        def has(row):
            return row.model is not None and (table, prop) not in self.stub.silent and (
                prop in self.stub.answered_by_all or prop.split('.')[0] in self.stub.model.members_of(row.model)
                ) and (row.names, prop) not in self.stub.unreadable
        return [(id(r), True, answer(r)) if has(r) else (id(r), False, None) for r in self.rows]

    def get_param_values(self, parameter, **kwargs):
        assert parameter == 'link.DisplayName'          # anything else is asked for by element
        return [name for _, _, name in self._answers('names', parameter, lambda r: r.names[0]) if name is not None]

    def _check(self, query):
        self.stub.changes.pop((query, self.name_columns[0]), lambda: None)()
        self.stub.check(query)

    def values_by_element(self, parameter, kind='value', input_set=None, **kwargs):
        if parameter == 'GetType().FullName':
            return [(id(r), r.model is not None, r.model) for r in self.rows]
        if kind == 'value':
            return self._answers(self.stub.tabulating, parameter, lambda r: r.values.get(parameter, 0.5))
        if kind == 'function':
            self._check('get_functions')
            return self._answers('functions', parameter, lambda r: r.functions.get(parameter, '').split(',')[0])
        assert kind == 'data source'
        # An unknown input set, or none, silently means the default one
        used = input_set if input_set in self.stub.input_sets else self.stub.input_sets[0]

        def path(row):
            fed_by = row.series.get(parameter)
            if not fed_by:
                return ''
            source, series = fed_by[0]    # Veneer reports only the first
            return '/dataSources/%s/%s/%s' % (self.stub.folders.get(source, source), used, _safe(series))
        return self._answers('inputs', parameter, path)

    def tabulate_parameters(self, *args, **kwargs):
        self._check('tabulate_parameters')
        self.stub.tabulating = 'parameter values'
        return super().tabulate_parameters(*args, **kwargs)

    def tabulate_input_values(self, *args, **kwargs):
        self._check('tabulate_input_values')
        self.stub.tabulating = 'input values'
        return super().tabulate_input_values(*args, **kwargs)

    def tabulate_inputs(self, *args, **kwargs):
        self._check('tabulate_inputs')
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

    def _asked_about(self, model_type):
        # The scripts for these import the type by its name
        if re.search('[^A-Za-z0-9_.]', model_type):
            raise Exception('Source could not read the script')
        return self.types[model_type]

    def find_inputs(self, model_type):
        return list(self._asked_about(model_type)['inputs'])

    def find_parameters(self, model_type):
        return list(self._asked_about(model_type)['parameters'])

    def members_of(self, model_type):
        names = self.types[model_type]['inputs'] + self.types[model_type]['parameters']
        if any(row.model == model_type for row in self.stub.links):
            names = names + ['link']                # every kind of routing has its link
        return {n.split('.')[0]: 'Double' for n in names}

    def find_properties(self, model_type):
        self._asked_about(model_type)
        return self.members_of(model_type)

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
            'scenario.Name': self.stub.scenario,
            config + 'GetType().FullName': self.stub.analysis[0],
            config + 'Name': self.stub.analysis[1],
            'scenario.Network.DefaultInputSet.Name': self.stub.input_sets[0],
            config + 'StartDate' + INVARIANT: '2007-01-01',
            config + 'EndDate' + INVARIANT: self.stub.end_date,
            config + 'TimeStep.Name': 'Daily',
            config + 'TimeStep.GetTimeSpan().TotalSeconds': self.stub.timestep_seconds,
        }[expression]

    def _init_script(self, namespace=None):
        return ''

    def _safe_run(self, script):
        self.scripts.append(script)
        result = None
        if _changes_the_project(script):
            self.stub.events.append(next((name for name, sign in (
                ('stop saving results', 'AutoExport'), ('reload', '.Reload(')) if sign in script), script))
        if 'AutoExport' in script:
            result = _response(self.stub.still_saving)
        elif 'find_owner' in script:
            uses = list(self.stub.other_uses)
            for kind, rows in (('runoff', self.stub.runoff), ('routing', self.stub.links)):
                for position, row in enumerate(rows):
                    def use(what, prop, name, same=True):
                        # A link's own properties are reached through its routing model
                        owner = 'link' if prop.startswith('link.') else kind
                        return [what, owner, position, ' / '.join(row.names), prop.split('.')[-1], name, same]
                    uses += [use('time series', prop, self.stub.shown(*fed_by), fed_by not in self.stub.mismatched)
                             + ['%s/%s' % fed_by]
                             for prop, series in row.series.items() for fed_by in series]
                    uses += [use('function', prop, name)
                             for prop, names in row.functions.items() for name in names.split(',')]
            # The last item tells apart time series, or functions, of one name
            result = _response([u if len(u) == 8 else u + [u[5]] for u in uses])
        elif 'IConstituentFilterModelFlowModifier' in script:
            self.stub.check('model facts')
            members = [[t, sorted(self.members_of(t))] for t, own in self.stub.model_facts['types']
                       if not own and t in self.types]
            result = _response(dict({'members': members}, **self.stub.model_facts))
        elif 'GetRSScenarios' in script:
            result = _response(self.stub.scenarios)
        elif 'CatchmentsConfiguration' in script:
            result = _response([self.stub.runoff_at_end, self.stub.other_routing])
        elif 'UnaccountedDifferenceMode' in script:
            result = _response(self.stub.gauges)
        elif 'UseAnalyticalSolution' in script:
            result = _response(self.stub.unstated)
        elif 'GetInstructions' in script:
            result = _response(self.stub.start_changes)
        elif '.Reload(' in script:
            self.stub.events[-1] += ' ' + script.split('DataGroups[')[1].split(']')[0]
            result = _response(self.stub.reload_answer)
            for series in self.stub.series.values():
                series.update(self.stub.reload_values)
        elif 'GetInputSetItem' in script:
            result = _response(self.stub.used_items())
        elif 'InputSets' in script:
            result = _response(self.stub.input_sets)
        return {'Exception': None, 'Response': result}


class StubVeneer:
    double_escape_slashes = True
    user = 'STUB_USER'
    host_exe = 'C:\\Program Files\\Source\\Veneer.exe'
    project = 'D:\\Flow Models\\Trial 2\\Mini.rsproj'
    source_version = '6.10.0.1'
    link_names = ['link 1']

    def __init__(self):
        self.network_json = {'type': 'FeatureCollection', 'features': [
            {'id': '/network/link/0', 'type': 'Feature', 'geometry': None,
             'properties': {'name': 'link 1', 'feature_type': 'link',
                            'from_node': '/network/nodes/0', 'to_node': '/network/nodes/1'}}] + [
            {'id': '/network/catchments/%s' % name, 'type': 'Feature', 'geometry': None,
             'properties': {'name': name, 'feature_type': 'catchment'}} for name in ('A', 'B')]}
        self.scenario = 'Scenario 1'      # the one that is open
        self.scenarios = ['Scenario 1']
        self.input_sets = [DEFAULT]
        self.selected = DEFAULT
        self.sets_without_data = []
        self.items = None                 # the input sets of each item of a data source, if not one each
        self.parents = {}                 # input set -> its parent
        self.reloads = None               # the input sets of an item that is reloaded for a run
        self.only_flagged = False         # whether Source leaves that item alone, though it is set to reload
        self.reload_answer = ['reloaded', 0]
        self.reload_values = {}           # series -> its values once reloaded
        self.start_changes = []
        self.unstated = []                # [kind, name] of settings no table states
        # Only a run gives the links the saved option. Until then they say False, whatever it is
        self.runoff_at_end = True
        self.other_routing = []           # [link, type] for routing that's not storage or straight through
        self.constituent_sources = ['Default']
        self.model_facts = {'types': [], 'filters': []}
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
        self.answered_by_all = set()      # properties that Source gives a value of for any model
        self.unreadable = set()           # (names of an element, property) that Source can't read
        self.changes = {}                 # (query, first name column) -> what the user does in Source just before it
        self.mismatched = set()
        self.other_uses = []
        self.gauges = []                  # [position, name, mode as text]
        self.analysis = ('RiverSystem.MultiRunning.SingleConfiguration', 'Single analysis')
        self.end_date = '2007-01-03'
        self.timestep_seconds = 86400.0
        self.still_saving = []
        self.events = []                  # everything that changes the project
        self.run_status = 'RunSuccess'
        self.results = [('link 1', 'Downstream Flow Volume', [10.0, 20.0, 30.0]),
                        ('Outlet', 'Downstream Flow Volume', [11.0, 21.0, 31.0]),
                        ('link 1', 'Downstream Flow Volume Lost', [0.0, 0.0, 0.0])]
        self.failing = set()
        self.tabulating = None
        self.series_requests = []

        self.model = StubModel(self)
        self.model.simulation = Namespace()
        self.model.simulation.current_input_set = lambda: self.selected
        self.model.simulation.clear_recorder_sets = lambda: self.events.append('clear recorder sets')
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

    def set_param(self, catchment, name, value):
        self.model.types['M']['parameters'].append(name)
        for row in self.runoff:
            row.values[name] = value if row.names[0] == catchment else ''

    def shown(self, source, series):
        return '%s/%s' % (self.folders.get(source, source), series)

    def item_sets(self):
        if self.items is not None:
            return self.items
        return [[s] for s in self.input_sets if s not in self.sets_without_data]

    def used_item(self):
        '''The position of the item Source uses, as Source 6.10 chooses it, or -1.'''
        top = self.lineage()[-1]
        return next((i for i, sets in enumerate(self.item_sets()) if top in sets), -1)

    def lineage(self):
        '''The current input set, and those it inherits from, up to the topmost.'''
        names = [self.selected or self.input_sets[0]]
        while names[-1] in self.parents:
            names.append(self.parents[names[-1]])
        return names

    def used_items(self):
        items, used = self.item_sets(), self.used_item()
        ignored = [n for n in self.lineage()[:-1] if any(n in sets for i, sets in enumerate(items) if i != used)]
        reloads = used >= 0 and items[used] == self.reloads and not self.only_flagged
        return [self.lineage()[-1], [[name, used, ignored, reloads] for name in self.series]]

    # --- Veneer

    def status(self):
        self.check('status')
        return {'HostExe': self.host_exe, 'ProjectFullFilename': self.project, 'User': self.user,
                'ProjectFile': self.project and self.project.split('\\')[-1],
                'SourceVersion': self.source_version, 'Version': 20261104}

    def drop_all_runs(self):
        self.events.append('drop runs')

    def configure_recording(self, enable=[], disable=[]):
        self.events.append(('record', enable, disable))

    def run_model(self, **kwargs):
        assert not kwargs                 # the project's own period
        self.check('run_model')
        self.events.append('run')
        return 302, 'runs/1'

    def retrieve_run(self, run='latest'):
        return self.results and {'Status': self.run_status, 'Results': [
            {'NetworkElement': n, 'RecordingElement': v, 'RecordingVariable': v,
             'TimeSeriesUrl': str(i)} for i, (n, v, _) in enumerate(self.results)]}

    def retrieve_multiple_time_series(self, run_data=None, criteria={}, name_fn=None):
        found = [(name_fn(r), self.results[int(r['TimeSeriesUrl'])][2]) for r in run_data['Results']]
        df = pd.DataFrame(dict(found), index=[datetime(2007, 1, d) for d in (1, 2, 3)][:len(found[0][1])])
        df.attrs['units'] = {n: self.result_units for n, _ in found}
        return df

    result_units = 'm\u00b3'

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
            'Items': [{'Name': '/'.join(sets), 'InputSets': sets, 'Details': details(series),
                       'ReloadOnRun': sets == self.reloads,
                       'Filename': 'C:\\Users\\%s\\%s.csv' % (self.user, name)}
                      for sets in self.item_sets()]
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
    try:
        BundleExtractor(stub, str(dest)).extract_source_config()
    finally:
        assert stub.events == []         # refused or not, the project is as it was


def write_bundle(stub, *args, **options):
    try:
        return veneer.bundle.write_bundle(stub, *args, **options)
    finally:
        assert options or stub.events == []       # changes are made only if asked for


def warnings_of(folder):
    '''The items of the export's warnings, by code.'''
    warnings = json.loads((folder/'run_config.json').read_text())['warnings']
    for w in warnings:
        assert set(w) == {'code', 'message', 'items'} and w['message'] == veneer.bundle.WARNINGS[w['code']]
    assert len({w['code'] for w in warnings}) == len(warnings)
    return {w['code']: w['items'] for w in warnings}


def read(folder, name, **kwargs):
    return pd.read_csv(folder / (name + '.csv.gz'), index_col=0, **kwargs)


def test_network_is_written_as_returned(stub, tmp_path):
    extract(stub, tmp_path)
    assert json.loads((tmp_path/'network.json').read_text()) == stub.network_json


def _without_subcatchments(stub):
    stub.network_json['features'] = [
        f for f in stub.network_json['features'] if f['properties']['feature_type'] != 'catchment']
    for rows in (stub.areas, stub.runoff, stub.generation):
        rows.clear()


def test_an_empty_scenario_is_refused(stub, tmp_path):
    _without_subcatchments(stub)
    stub.network_json['features'].clear(); stub.links.clear(); stub.transport.clear(); stub.series.clear()
    with pytest.raises(BundleError, match='Scenario 1, has no model to export: it is empty'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(tmp_path.iterdir())


def test_a_scenario_without_subcatchments_is_refused(stub, tmp_path):
    _without_subcatchments(stub)
    with pytest.raises(BundleError, match='Scenario 1, has no catchment model to export: .* no subcatchments'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(tmp_path.iterdir())


def test_subcatchments_without_runoff_models_are_exported(stub, tmp_path):
    for row in stub.runoff:
        row.model, row.series, row.functions = None, {}, {}
    extract(stub, tmp_path)
    assert read(tmp_path, 'runoff_models')['model'].isna().all()


def test_units_and_constituents_are_listed(stub, tmp_path):
    extract(stub, tmp_path)
    assert json.loads((tmp_path/'fus.json').read_text()) == ['Forest']
    assert json.loads((tmp_path/'constituents.json').read_text()) == ['TSS']


def test_changes_to_a_project_are_recognised():
    scripts = {name: re.sub('%[sd%]', lambda m: '%' if m.group() == '%%' else '1', value)
               for name, value in vars(veneer.bundle_scripts).items() if name.endswith('_SCRIPT')}
    assert {name for name, script in scripts.items() if _changes_the_project(script)} == {'RELOAD_SCRIPT', 'STOP_SAVING_SCRIPT'}
    assert _changes_the_project('scenario.Network.ResetAssuranceManager()')
    assert _changes_the_project('x = scenario.GetScenarioConfiguration[CatchmentsConfiguration]()')    # adds a missing one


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


def test_several_constituent_sources_are_exported(stub, tmp_path):
    stub.constituent_sources = ['Default', 'Other']
    extract(stub, tmp_path)
    assert (tmp_path/'cgmodels.csv.gz').exists()


def test_the_models_of_two_constituent_sources_are_told_apart(stub, tmp_path):
    stub.constituent_sources = ['Default', 'Other']
    stub.generation[:] = [Row((c, 'Forest', 'TSS', source), 'Bare', {'c': value}) for c, source, value in (
        ('A', 'Default', 1.0), ('A', 'Other', 2.0), ('B', 'Default', 3.0), ('B', 'Other', 4.0))]
    extract(stub, tmp_path)
    models = read(tmp_path, 'cgmodels')
    assert models[models['Catchment'] == 'A'].values.tolist() == [
        ['A', 'Forest', 'TSS', 'Default', 'Bare'], ['A', 'Forest', 'TSS', 'Other', 'Bare']]
    values = read(tmp_path, 'cg-Bare')
    assert len(values) == len(read(tmp_path, 'cgi-Bare')) == len(models) == 4
    assert values[['Catchment', 'ConstituentSource', 'c']].values.tolist() == [
        ['A', 'Default', 1.0], ['A', 'Other', 2.0], ['B', 'Default', 3.0], ['B', 'Other', 4.0]]


# --- Constituent models, which are not a reason to stop unless a filter changes the flow

# Its type, whether it is Source's own, where it is, and whether it changes the flow
FILTER = ['RiverSystem.Example.Removal', True, 'Upper Creek / Crops / TSS', False]


def test_a_filter_that_changes_flow_stops_the_export(stub, tmp_path):
    stub.model_facts['filters'] = [FILTER, ['Example.Plugins.Wetland', False, 'Mill Creek / Crops / TSS', True]]
    with pytest.raises(BundleError) as e:
        extract(stub, tmp_path)
    assert 'Example.Plugins.Wetland' in str(e.value) and 'Mill Creek / Crops / TSS' in str(e.value)
    assert 'change the flow' in str(e.value) and 'Removal' not in str(e.value)
    assert not list(tmp_path.iterdir())           # known before any table is written


@pytest.mark.parametrize('own, whose', [(True, 'part of Source itself'), (False, 'from a plugin')])
def test_the_refusal_says_whose_a_filter_that_changes_flow_is(stub, tmp_path, own, whose):
    stub.model_facts['filters'] = [['Example.Wetland', own, place, True] for place in (
        'Mill Creek / Crops / TSS', 'Mill Creek / Crops / TSS', 'Upper Creek / Crops / TSS')]
    with pytest.raises(BundleError) as e:
        extract(stub, tmp_path)
    problem, = e.value.problems
    assert '(Example.Wetland, %s)' % whose in problem
    assert problem.count('Mill Creek / Crops / TSS') == problem.count('Upper Creek / Crops / TSS') == 1


@pytest.mark.parametrize('count, end', [(3, 'Place 1, Place 2, Place 3'), (4, 'Place 1, Place 2, Place 3 and 1 other place'),
                                        (468, 'Place 1, Place 2, Place 3 and 465 other places')])
def test_a_filter_in_many_places_names_the_first_few(stub, tmp_path, count, end):
    stub.model_facts['filters'] = [['Example.Wetland', False, 'Place %d' % (i + 1), True] for i in range(count)]
    with pytest.raises(BundleError) as e:
        extract(stub, tmp_path)
    assert e.value.problems == ['a filter (Example.Wetland, from a plugin) on ' + end]


def test_in_stream_models_that_could_not_be_read_give_a_warning(stub, tmp_path):
    stub.model_facts['unread'] = ['RiverSystem.NewData']
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'in_stream_models_unread': ['RiverSystem.NewData']}


def test_other_filters_are_listed_once_by_type(stub, tmp_path):
    stub.model_facts['filters'] = [FILTER, FILTER[:2] + ['Mill Creek / Crops / TSS', False]]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'constituent_filters': ['RiverSystem.Example.Removal']}


def test_a_plugins_constituent_models_are_named(stub, tmp_path):
    stub.generation.append(Row(('B', 'Forest', 'TSS', 'Default'), 'Example.Plugins.PondDecay'))
    stub.model.types['Example.Plugins.PondDecay'] = {'inputs': [], 'parameters': []}
    stub.model_facts['types'] = [['Example.Plugins.PondDecay', False]]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path)['plugin_constituent_models'] == ['Example.Plugins.PondDecay']


def test_a_plugins_filter_and_in_stream_model_are_named_too(stub, tmp_path):
    stub.transport[0].model = 'Example.Plugins.Settling'
    stub.model.types['Example.Plugins.Settling'] = {'inputs': [], 'parameters': []}
    # The last is on something without a table, such as a node
    stub.model_facts['types'] = [['T', True], ['Example.Plugins.Settling', False], ['Example.Plugins.Mixing', False]]
    stub.model_facts['filters'] = [FILTER, ['Example.Plugins.Strip', False, 'Mill Creek / Crops / TSS', False]]
    extract(stub, tmp_path)
    found = warnings_of(tmp_path)
    assert sorted(found['plugin_constituent_models']) == [
        'Example.Plugins.' + name for name in ('Mixing', 'Settling', 'Strip')]
    assert found['constituent_filters'] == ['RiverSystem.Example.Removal', 'Example.Plugins.Strip']


def test_a_plugins_runoff_and_routing_are_not_constituent_models(stub, tmp_path):
    stub.model_facts['types'] = [['M', False], ['R', False], ['T', True]]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {}


def test_model_facts_are_kept_for_the_tables(stub, tmp_path):
    # Two types of one name, from two assemblies: Source's own only if both are
    stub.model_facts = {'types': [['M', True], ['Twice', True], ['Twice', False], ['R', False], ['R', True]],
                        'filters': [FILTER]}
    extractor = BundleExtractor(stub, str(tmp_path))
    seen = []
    write_csv = extractor.write_csv
    extractor.write_csv = lambda *args: (seen.append(extractor.model_facts), write_csv(*args))
    extractor.extract_source_config()
    assert seen[0] == {'own': {'M': True, 'Twice': False, 'R': False}, 'filters': [FILTER]}


@pytest.mark.parametrize('what', ['time series', 'function'])
def test_series_and_functions_on_constituent_models_are_left_out(stub, tmp_path, what):
    stub.other_uses = [[what, 'constituent', -1, 'constituents of A / Forest / TSS', 'Load', 'Observed TSS', True]]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'constituent_attachments': ['Observed TSS']}


# --- That values stay with their elements

CHANGED = 'The model was changed in Source during the export. Export it again'


@pytest.mark.parametrize('query', ['tabulate_parameters', 'tabulate_input_values', 'tabulate_inputs', 'get_functions'])
@pytest.mark.parametrize('place', ['unit', 'link'])
@pytest.mark.parametrize('has_the_same', [True, False])
def test_a_type_that_changes_during_the_export_stops_it(stub, tmp_path, query, place, has_the_same):
    rows, old = (stub.runoff, 'M') if place == 'unit' else (stub.links, 'R')
    rows.append(Row(('C', 'Forest') if place == 'unit' else ('link 2',), old))
    stub.model.types['N'] = {kind: (names if has_the_same else []) + ['more'] for kind, names in stub.model.types[old].items()}

    def change():
        rows[-1].model, rows[-1].values = 'N', {name: 77.0 for name in ('pet', 'rainfall', 'x')}
    stub.changes[query, 'Catchment' if place == 'unit' else 'NetworkElement'] = change
    with pytest.raises(BundleError, match=CHANGED):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(tmp_path.iterdir()) and rows[-1].model == 'N'


@pytest.mark.parametrize('place', ['unit', 'link'])
def test_an_element_that_is_renamed_during_the_export_stops_it(stub, tmp_path, place):
    rows = stub.runoff if place == 'unit' else stub.links
    stub.changes['get_functions', 'Catchment' if place == 'unit' else 'NetworkElement'] = lambda: setattr(
        rows[0], 'names', ('New name',) + rows[0].names[1:])
    with pytest.raises(BundleError, match=CHANGED):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')


@pytest.mark.parametrize('change', [
    lambda rows: rows.reverse(), lambda rows: rows.pop(), lambda rows: rows.append(Row(('C', 'Forest'), 'M')),
    lambda rows: rows.__setitem__(1, Row(('B', 'Forest'), 'M'))])            # deleted, and another made of that name
def test_elements_that_change_during_the_export_stop_it(stub, tmp_path, change):
    stub.changes['tabulate_inputs', 'Catchment'] = lambda: change(stub.runoff)
    with pytest.raises(BundleError, match=CHANGED):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')


@pytest.mark.parametrize('table', ['parameters', 'inputs'])
def test_two_wrong_answers_that_cancel_out_stop_the_export(stub, tmp_path, table):
    # As many values as models that have the setting, but not theirs
    prop = 'k' if table == 'parameters' else 'pet'
    stub.runoff.insert(0, Row(('A', 'Crop'), 'Bare'))
    stub.answered_by_all, stub.unreadable = {prop}, {(('B', 'Forest'), prop)}
    with pytest.raises(BundleError, match='%s of M: Source returned 2 values for 2 models, .*A / Crop' % prop):
        extract(stub, tmp_path)


def test_a_value_that_source_cannot_read_is_named(stub, tmp_path):
    stub.unreadable = {(('B', 'Forest'), 'k')}
    with pytest.raises(BundleError, match='k of M: Source returned 1 values for 2 models, and none for B / Forest'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('kind, depth', [('value', 1.5), ('data source', 'rain on Depth in Dry %'), ('function', 'f on Depth')])
def test_every_element_gets_one_answer(monkeypatch, kind, depth):
    '''The script of values_by_element, run on stand-ins for Source's objects.'''
    class Unreadable(Runoff):
        @property
        def Depth(self):
            raise Exception('Not now')

    def path_of(model, path):
        for name in path.split('.'):
            model = getattr(model, name)
        return path.split('.')[-1]
    helpers = SourceObject(
        FindDataSource=lambda scenario, holder, path, input_set: 'rain on %s in %s' % (path_of(holder, path), input_set),
        FindFunction=lambda scenario, holder, path: 'f on ' + path_of(holder, path))
    clr = types.ModuleType('clr')
    clr.AddReference = clr.ImportExtensions = lambda name: None
    system = types.ModuleType('System')
    system.__path__, system.Linq = [], None
    runtime = types.ModuleType('System.Runtime.CompilerServices')
    runtime.RuntimeHelpers = SourceObject(GetHashCode=id)
    parts = ['FlowMatters', 'Source', 'Veneer', 'RemoteScripting']
    module = types.ModuleType(parts[0])
    monkeypatch.setitem(sys.modules, parts[0], module)
    for n in (1, 2, 3):
        setattr(module, parts[n], types.ModuleType(parts[n]))
        module = getattr(module, parts[n])
        monkeypatch.setitem(sys.modules, '.'.join(parts[:n + 1]), module)
    module.ScriptHelpers = helpers
    for name, module in [('clr', clr), ('System', system), ('System.Runtime', types.ModuleType('System.Runtime')),
                         ('System.Runtime.CompilerServices', runtime), ('.'.join(parts + ['ScriptHelpers']), helpers)]:
        monkeypatch.setitem(sys.modules, name, module)

    units = [[Runoff(Depth=1.5), None], [], [Runoff(), Unreadable(), Runoff(Depth=1.5)]]
    units = [[SourceObject(rainfallRunoffModel=m) for m in found] for found in units]
    scenario = SourceObject(Network=SourceObject(Catchments=[SourceObject(FunctionalUnits=found) for found in units]))

    def run(script, run_async=False):
        variables = {'scenario': scenario}
        exec(script, variables)
        return {'Exception': None, 'Response': _response(variables['result'])}
    model = veneer.server_side.VeneerIronPython(SourceObject(run_server_side_script=run))
    found = model.catchment.runoff.values_by_element('Depth', kind, input_set='Dry %')
    assert found == [(str(id(unit)), has, depth if has else None) for unit, has in zip(
        sum(units, []), (True, False, False, False, True))]


# --- Settings of a plugin's models that can't be exported

WET = 'Example.Plugins.WetPlainModel'
PRIVATE = 'C:\\Users\\someone\\table.csv'


def _use_plugin(stub, name=WET, inputs=(), parameters=(), rows=1, **values):
    """Give the last units a plugin's runoff model, which has no series or functions."""
    stub.model.types[name] = {'inputs': list(inputs), 'parameters': list(parameters)}
    stub.model_facts['types'] = stub.model_facts['types'] + [[name, False]]
    for row in stub.runoff[-rows:]:
        row.model, row.values, row.series, row.functions = name, dict(values), {}, {}


def test_a_plugins_private_setting_is_replaced(stub, tmp_path, caplog):
    _use_plugin(stub, parameters=['TableFile', 'Rate'], rows=2, TableFile=PRIVATE, Rate=0.25)
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        out = write_bundle(stub, tmp_path/'m.zip', 'M')
    with zipfile.ZipFile(out) as z:
        table = pd.read_csv(z.open('rr-%s.csv.gz' % WET), compression='gzip')
        assert not any(b'someone' in (gzip.decompress(z.read(n)) if n.endswith('.gz') else z.read(n)) for n in z.namelist())
    assert list(table['TableFile']) == ['(left out: private)'] * 2 and list(table['Rate']) == [0.25] * 2
    warning, = _warnings_in(out)
    assert (warning['code'], warning['items']) == ('private_settings', [WET])
    assert WET in caplog.text and 'someone' not in caplog.text


@pytest.mark.parametrize('value', [
    PRIVATE, '\\\\server\\share', ['C:\\Users\\someone\\a.csv', 'b'], 'C_Users_STUB_USER_rain_csv', 'see "D:\\a, b\\c.csv"'])
def test_only_the_private_values_of_a_plugin_are_replaced(stub, tmp_path, value):
    _use_plugin(stub, inputs=['P'], parameters=['Note'], rows=2, Note='Upper, Creek')
    stub.runoff[1].values.update(Note=value, P=value)
    with zipfile.ZipFile(write_bundle(stub, tmp_path/'m.zip', 'M')) as z:
        for table, prop, other in (('rr', 'Note', 'Upper, Creek'), ('rri', 'P', '0.5')):
            values = pd.read_csv(z.open('%s-%s.csv.gz' % (table, WET)), compression='gzip', dtype=str)[prop]
            assert list(values) == [other, '(left out: private)']


def test_sources_own_private_setting_still_stops_the_export(stub, tmp_path):
    stub.model_facts['types'] = [['M', True]]
    stub.set_param('A', 'TableFile', PRIVATE)
    with pytest.raises(BundleError, match='rr-M.csv.gz would include private text'):
        write_bundle(stub, tmp_path/'m.zip', 'M')
    assert not list(tmp_path.iterdir())


def test_a_private_setting_of_a_link_with_a_plugins_routing_still_stops_the_export(stub, tmp_path):
    stub.model_facts['types'] = [['R', False]]           # link. leads to the link, which is Source's own
    stub.links[0].values['link.Length'] = PRIVATE
    with pytest.raises(BundleError, match='fr-R.csv.gz would include private text'):
        write_bundle(stub, tmp_path/'m.zip', 'M')


@pytest.mark.parametrize('what', ['element', 'column', 'series'])
def test_private_names_still_stop_the_export_for_a_plugin(stub, tmp_path, what):
    name = 'C_Users_someone_rain'
    _use_plugin(stub, inputs=['P'], parameters=[name] if what == 'column' else [])
    if what == 'element':
        stub.runoff[-1].names = ('B', name)
    if what == 'series':
        stub.series[name] = {'rain': [1.0, 2.0, 3.0]}
        stub.runoff[-1].series = {'P': [(name, 'rain')]}
    with pytest.raises(BundleError, match='would include private text.*' + name):
        write_bundle(stub, tmp_path/'m.zip', 'M')


@pytest.mark.parametrize('name', ['Example.Plugins.Wet<Plain>', 'Example.Plugins.Wet|Plain', 'Example.Plugins.Wet`1[[A, B]]',
                                  'Example.Plugins.Wet\u00e9', 'Example.Plugins.Wet' + 'x' * 132,
                                  # A file can, but a script can't import them
                                  'Example.Plugins.Outer+Wet', 'Example.Plugins-2.Wet', 'Example.2.Wet'])
def test_a_type_name_a_file_cannot_hold(stub, tmp_path, name):
    # It has an input of Source's own model, so Source answers for it too when asked about that
    _use_plugin(stub, name, inputs=['pet'], parameters=['k', 'Depth'], k=9.0)
    stub.runoff.reverse()
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'settings_not_exported': [name]}
    assert list(read(tmp_path, 'runoff_models')['model']) == [name, 'M']
    assert not [p for p in tmp_path.iterdir() if 'Wet' in p.name]
    # The values of the others are still with the right elements
    for table, prop, value in (('rr', 'k', 1.0), ('rr-functions', 'k', '$f'), ('rr-inputs', 'pet', '/dataSources/rain/%s/rain' % DEFAULT)):
        df = read(tmp_path, table + '-M')
        assert list(df['Catchment']) == ['A'] and list(df[prop]) == [value]


def test_a_type_name_of_150_characters_is_exported(stub, tmp_path):
    name = 'Example.Plugins.' + 'x' * 134
    _use_plugin(stub, name)
    with zipfile.ZipFile(write_bundle(stub, tmp_path/'m.zip', 'M')) as z:
        assert json.loads(z.read('run_config.json'))['warnings'] == [] and 'rr-%s.csv.gz' % name in z.namelist()


def test_values_that_may_be_of_a_type_that_cannot_be_named_stop_the_export(stub, tmp_path):
    _use_plugin(stub, 'Example.Plugins.Wet<Plain>', inputs=['pet'])
    stub.model_facts['members'] = []
    with pytest.raises(BundleError, match='what settings .*Example.Plugins.Wet<Plain>'):
        extract(stub, tmp_path)
    # Nor may Source answer for more or fewer models than have the setting
    stub.model_facts['members'] = [['Example.Plugins.Wet<Plain>', ['Other']]]
    with pytest.raises(BundleError, match='returned 2 values for 1 models'):
        extract(stub, tmp_path)


NESTED, GENERIC = 'Example.Plugins.Outer+Reach', 'Example.Plugins.GenericReach`1[[Grass, B]]'


@pytest.mark.parametrize('left_out', [
    {0: NESTED}, {1: NESTED}, {3: NESTED}, {0: NESTED, 2: GENERIC}, {1: GENERIC, 2: GENERIC}, {0: NESTED, 3: GENERIC},
    {0: NESTED, 1: GENERIC, 2: NESTED, 3: NESTED}])
def test_the_values_of_other_links_stay_with_them(stub, tmp_path, left_out):
    stub.model.types['Q'] = {'inputs': ['link.RainFall'], 'parameters': ['x', 'link.Length']}
    stub.series['evap'] = {'evap%d' % i: [1.0, 1.0, 1.0] for i in range(4)}
    stub.links[:] = [Row(('reach %d' % i,), left_out.get(i, 'RQ'[i % 2]), {'x': i + 0.25, 'link.Length': 100.0 + i})
                     for i in range(4)]
    for i, row in enumerate(stub.links):
        if i in left_out:
            stub.model.types[row.model] = {'inputs': ['link.RainFall'], 'parameters': ['x', 'link.Length']}
            stub.model_facts['types'].append([row.model, False])
        else:
            row.series, row.functions = {'link.RainFall': [('evap', 'evap%d' % i)]}, {'x': '$f%d' % i}
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'settings_not_exported': list(dict.fromkeys(left_out.values()))}
    models = read(tmp_path, 'routing_models')
    assert list(zip(models['NetworkElement'], models['model'])) == [(r.names[0], r.model) for r in stub.links]
    for m in 'RQ':
        rows = [i for i, row in enumerate(stub.links) if row.model == m]
        assert (tmp_path/('fr-%s.csv.gz' % m)).exists() == bool(rows)
        if rows:
            found = [read(tmp_path, '%s-%s' % (table, m)) for table in ('fr', 'fr-inputs', 'fr-functions')]
            assert all(list(t['NetworkElement']) == ['reach %d' % i for i in rows] for t in found)
            assert list(found[0]['x']) == [i + 0.25 for i in rows]
            assert list(found[0]['link.Length']) == [100.0 + i for i in rows]
            assert [p.split('/')[-1] for p in found[1]['link.RainFall']] == ['evap%d' % i for i in rows]
            assert list(found[2]['x']) == ['$f%d' % i for i in rows]


def test_a_link_that_source_gives_no_name_for_stops_the_export(stub, tmp_path):
    stub.links.append(Row(('link 2',), 'R'))
    routing = stub.model.link.routing
    routing.enumerate_names = lambda **kwargs: [('link 1',)]
    with pytest.raises(BundleError, match='link.routing: Source returned 1 names for 2 models'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('facts', [[['Source.Wet<Plain>', True]], []])       # or nobody can say whose it is
def test_sources_own_type_name_that_a_file_cannot_hold_stops_the_export(stub, tmp_path, facts):
    _use_plugin(stub, 'Source.Wet<Plain>')
    stub.model_facts['types'] = facts
    with pytest.raises(BundleError, match='Source.Wet<Plain>, part of Source itself'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('name', ['Source.Outer+Wet', 'Source.Wet-2'])
def test_sources_own_type_that_cannot_be_asked_about_stops_the_export(stub, tmp_path, name):
    _use_plugin(stub, name)
    stub.model_facts['types'] = [[name, True]]
    with pytest.raises(BundleError, match='find_inputs failed'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('form', ['Example.Plugins.%s<A>', 'Example.Plugins.Outer+%s', 'Example.Plugins-2.%s'])
def test_constituent_and_routing_types_whose_names_cannot_be_used(stub, tmp_path, form):
    names = [form % n for n in ('Pond', 'Slow', 'Settling')]
    for row, name in zip((stub.generation[0], stub.links[0], stub.transport[0]), names):
        row.model = name
        stub.model.types[name] = {'inputs': [], 'parameters': []}
        stub.model_facts['types'].append([name, False])
    extract(stub, tmp_path)
    found = warnings_of(tmp_path)
    assert sorted(found['settings_not_exported']) == sorted(names)
    assert not [p for p in tmp_path.iterdir() if any(n in p.name for n in ('Pond', 'Slow', 'Settling'))]


@pytest.mark.parametrize('what', ['time series', 'function'])
def test_a_series_on_an_unlisted_property(stub, tmp_path, what):
    _use_plugin(stub, inputs=['P'])
    stub.other_uses = [[what, 'runoff', 1, 'B / Forest', 'Depth', 'Depths', True]]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'unlisted_settings': ['Depths']}
    # The same on Source's own
    stub.model_facts['types'] = [[WET, True]]
    with pytest.raises(BundleError, match='Depth of B / Forest: %s Depths is on a property not listed' % what):
        extract(stub, tmp_path)


def test_a_series_on_a_type_that_cannot_be_named_is_left_out(stub, tmp_path):
    _use_plugin(stub, 'Example.Plugins.Wet<Plain>', inputs=['pet'])
    stub.series['wet'] = {'depth': [1.0, 2.0, 3.0]}
    stub.runoff[-1].series = {'pet': [('wet', 'depth')]}
    extract(stub, tmp_path)
    assert warnings_of(tmp_path)['unlisted_settings'] == ['wet/depth']
    assert 'wet' not in (tmp_path/'input_series.json').read_text()


def test_a_listed_input_that_source_gives_no_series_for_still_stops_the_export(stub, tmp_path):
    _use_plugin(stub, inputs=['P'])
    stub.other_uses = [['time series', 'runoff', 1, 'B / Forest', 'P', 'Depths', True]]
    with pytest.raises(BundleError, match='P of B / Forest'):
        extract(stub, tmp_path)


def test_a_series_on_a_link_with_a_plugins_routing_still_stops_the_export(stub, tmp_path):
    stub.model_facts['types'] = [['R', False]]
    stub.other_uses = [['time series', 'link', 0, 'link 1', 'Flux', 'Seepage', True]]
    with pytest.raises(BundleError, match='Flux of link 1: time series Seepage is on the link itself, which') as e:
        extract(stub, tmp_path)
    assert 'its model' not in str(e.value)
    stub.other_uses[0][1] = 'routing'                     # the plugin's model itself
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'unlisted_settings': ['Seepage']}


def test_the_members_of_plugins_types_are_given(scenario, monkeypatch):
    scenario.unit.rainfallRunoffModel = Runoff('Example.Plugins.Wet<Plain>', Depth=1.0)
    (name, members), = _model_facts(scenario, monkeypatch)['members']
    assert name == 'Example.Plugins.Wet<Plain>' and 'Depth' in members


def test_the_export_stops_if_source_cannot_say_what_the_filters_do(stub, tmp_path):
    stub.fail('model facts')
    with pytest.raises(BundleError, match='asking Source about constituent filters failed: Source said no'):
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


AT_TOP = 'link.ReceiveCatchmentFluxAtTop'


@pytest.mark.parametrize('runoff_at_end', [True, False])
@pytest.mark.parametrize('link_says', [False, True])          # as opened, or as the last run left it
def test_where_runoff_enters_a_link_is_what_a_run_would_use(stub, tmp_path, runoff_at_end, link_says):
    stub.model.types['R']['parameters'].append(AT_TOP)
    stub.links.append(Row(('link 2',), 'R'))
    for row in stub.links:
        row.values[AT_TOP] = link_says
    stub.runoff_at_end = runoff_at_end
    extract(stub, tmp_path)
    assert list(read(tmp_path, 'fr-R')[AT_TOP]) == [not runoff_at_end] * 2


LAG, LAURENSON_LAG, LAURENSON, MUSKINGUM = ['RiverSystem.Flow.%sWrapper' % n for n in (
    'LaggedFlowRouting', 'LaurensonLag', 'Laurenson', 'Muskingum')]


@pytest.mark.parametrize('types', [[LAG, LAG], [LAG, LAURENSON_LAG]])
def test_runoff_at_the_start_of_a_link_whose_table_cannot_say_so_stops_the_export(stub, tmp_path, types):
    stub.other_routing = [['link 1', types[0]], ['link 2', types[1]]]
    extract(stub, tmp_path)
    stub.runoff_at_end = False
    with pytest.raises(BundleError, match='start of each link') as e:
        extract(stub, tmp_path)
    assert 'link 1 (%s), link 2 (%s)' % tuple(types) in str(e.value)
    assert 'to add the runoff at the end' in str(e.value)
    assert "doesn't support" in str(e.value)


def test_runoff_at_the_start_of_links_with_unknown_routing_is_a_warning(stub, tmp_path, caplog):
    stub.other_routing = [['link 1', MUSKINGUM], ['link 2', 'Example.Plugins.SlowReachRouting']]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {}                   # the runoff is added at the end
    stub.runoff_at_end = False
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {'runoff_at_link_start': ['link 1', 'link 2']}
    assert 'link 1, link 2' in caplog.text


@pytest.mark.parametrize('other', [MUSKINGUM, LAURENSON, 'Some.Lag'])
def test_lagged_links_still_stop_it_and_only_they_are_named(stub, tmp_path, other):
    stub.other_routing = [['link 1', LAG], ['link 2', other]]
    stub.runoff_at_end = False
    with pytest.raises(BundleError, match='start of each link') as e:
        extract(stub, tmp_path)
    assert 'link 1' in str(e.value) and 'link 2' not in str(e.value)
    # The other would lose runoff added at the end
    assert 'to add the runoff at the end' not in str(e.value)


@pytest.mark.parametrize('bias, power, generic, used', [
    (0.0009, 1.0, True, (0, 1.0)), (-0.0009, 0.8, True, (0, 0.8)),
    (0.0009, 1.0009, True, (0, 1.0009)),              # Source looks at the power only if the bias isn't 0
    (0.2, 1.0009, True, (0.2, 1)), (0.2, 0.9991, True, (0.2, 1)),
    (0.001, 1.0, True, (0.001, 1.0)), (0.2, 1.002, True, (0.2, 1.002)), (0.2, 0.998, True, (0.2, 0.998)),
    (0.0009, 1.0009, False, (0.0009, 1.0009))])
def test_storage_routing_values_are_rounded_as_a_run_does(stub, tmp_path, bias, power, generic, used):
    stub.model.types['R']['parameters'] += ['InflowBias', 'IsGeneric', 'RoutingPower']
    stub.links.append(Row(('link 2',), 'R', {'InflowBias': 0.3, 'RoutingPower': 0.7, 'IsGeneric': True}))
    stub.links[0].values.update(InflowBias=bias, RoutingPower=power, IsGeneric=generic)
    extract(stub, tmp_path)
    table = read(tmp_path, 'fr-R')
    assert list(table['InflowBias']) == [used[0], 0.3]
    assert list(table['RoutingPower']) == [used[1], 0.7]
    assert list(table['IsGeneric']) == [generic, True]


def _runoff_entry(monkeypatch, configurations, default=True, routing=()):
    """What the script finds, for the configurations a scenario holds. It has no way to add one."""
    module = types.ModuleType('RiverSystem.ScenarioConfiguration')
    module.CatchmentsConfiguration = lambda: SourceObject(RunOffAtEnd=default)
    reflection = types.ModuleType('System.Reflection')
    reflection.BindingFlags = SourceObject(Instance=4, Public=16, NonPublic=32)
    for name, m in (('RiverSystem', types.ModuleType('RiverSystem')), ('RiverSystem.ScenarioConfiguration', module),
                    ('System', types.ModuleType('System')), ('System.Reflection', reflection)):
        monkeypatch.setitem(sys.modules, name, m)

    class Scenario(SourceObject):
        def GetType(self):
            held = SourceObject(GetValue=lambda scenario: configurations)
            return SourceObject(GetField=lambda name, flags: held if name == '_scenarioConfigurations' else None)
    links = [SourceObject(DisplayName='link %d' % i, FlowRouting=t and SourceObject(t)) for i, t in enumerate(routing)]
    variables = {'scenario': Scenario(Network=SourceObject(Links=links))}
    exec(veneer.bundle_scripts.RUNOFF_ENTRY_SCRIPT, variables)
    return variables['result']


def test_where_runoff_enters_comes_from_the_saved_option(monkeypatch):
    other = SourceObject('RiverSystem.ScenarioConfiguration.FunctionsConfiguration')

    def saved(at_end):
        return SourceObject('RiverSystem.ScenarioConfiguration.CatchmentsConfiguration', RunOffAtEnd=at_end)
    assert _runoff_entry(monkeypatch, [other, saved(False)]) == [False, []]
    assert _runoff_entry(monkeypatch, [saved(True)], default=False) == [True, []]
    assert _runoff_entry(monkeypatch, [other]) == [True, []]
    assert _runoff_entry(monkeypatch, [], default=False) == [False, []]


def test_links_whose_table_cannot_say_where_runoff_enters_are_found(monkeypatch):
    routing = ['RiverSystem.Flow.StorageRouting', 'RiverSystem.Flow.StraightThroughRouting', None,
               'RiverSystem.Flow.LaggedFlowRoutingWrapper']
    assert _runoff_entry(monkeypatch, [], routing=routing) == [
        True, [['link 3', 'RiverSystem.Flow.LaggedFlowRoutingWrapper']]]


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
    assert warnings_of(tmp_path) == {'gauge_observations': ['Weir']}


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
    script = next(s for s in stub.model.scripts if 'find_owner' in s)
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


def test_a_parent_input_set_supplies_the_series(stub, tmp_path):
    stub.input_sets = [DEFAULT, 'Dry']; stub.selected = 'Dry'; stub.sets_without_data = ['Dry']
    stub.parents = {'Dry': DEFAULT}; stub.move_source('rain', 'Weather/rain')
    extract(stub, tmp_path)
    path = '/dataSources/Weather/rain/Dry/rain'
    assert stub.series_requests == [('Weather%252Frain', 'rain', DEFAULT)]
    assert list(read(tmp_path, 'input_series').columns) == [path]
    assert set(read(tmp_path, 'rr-inputs-M')['pet']) == {path}
    assert list(json.loads((tmp_path/'input_series.json').read_text())) == [path]


def _inheriting(stub, *without_data):
    stub.input_sets = [DEFAULT, 'Dry', 'Drier', 'Driest']; stub.selected = 'Driest'
    stub.sets_without_data = list(without_data)
    stub.parents = {'Driest': 'Drier', 'Drier': 'Dry', 'Dry': DEFAULT}


@pytest.mark.parametrize('without_data, ignored', [
    (['Dry', 'Drier', 'Driest'], []), (['Dry', 'Drier'], ['Driest']), (['Drier'], ['Driest', 'Dry'])])
def test_the_topmost_input_set_supplies_the_series(stub, tmp_path, caplog, without_data, ignored):
    _inheriting(stub, *without_data)
    stub.series['unused'] = {'x': [0.0, 0.0, 0.0]}
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    assert stub.series_requests == [('rain', 'rain', DEFAULT)]
    assert list(read(tmp_path, 'input_series').columns) == ['/dataSources/rain/Driest/rain']
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == (1 if ignored else 0)
    assert all('rain' in m and 'for input set%s %s,' % ('s' if len(ignored) > 1 else '', ', '.join(ignored)) in m
               and 'ignores' in m and DEFAULT in m for m in messages)
    assert warnings_of(tmp_path) == ({'ignored_input_set_data': ['rain']} if ignored else {})


def test_a_topmost_input_set_without_data_stops_the_export(stub, tmp_path):
    _inheriting(stub, DEFAULT)                     # though the others have data
    with pytest.raises(BundleError, match='data source rain has no data for input set %s, .*Driest' % DEFAULT):
        extract(stub, tmp_path)


@pytest.mark.parametrize('items', [
    [['Base'], ['Base']], [['Base'], ['Base#']],      # Veneer would take the first
    [[]]])                                              # Veneer has no name for it
def test_an_item_veneer_cannot_find_by_input_set_stops_the_export(stub, tmp_path, items):
    stub.input_sets = ['Base', 'Base#', 'Dry']; stub.selected = 'Dry'
    stub.items = items; stub.parents = {'Dry': 'Base'}
    with pytest.raises(BundleError, match='rain.*Dry'):
        extract(stub, tmp_path)


def test_an_item_is_found_by_a_name_only_it_has(stub, tmp_path):
    stub.input_sets = ['Base', 'Wet', 'Dry']; stub.selected = 'Dry'
    stub.items = [['Base', 'Wet'], ['Base']]; stub.parents = {'Dry': 'Base'}
    extract(stub, tmp_path)
    assert stub.series_requests == [('rain', 'rain', 'Wet')]


def test_data_sources_listed_differently_by_source_and_veneer_stop_the_export(stub, tmp_path):
    listed = stub.data_sources
    stub.data_sources = lambda: [dict(d, Name='other') for d in listed()]
    with pytest.raises(BundleError, match='data sources'):
        extract(stub, tmp_path)


@pytest.mark.parametrize('column, same', [(0, True), (1, False)])
def test_the_column_is_checked_in_the_item_source_uses(column, same):
    # The item isn't for the current input set
    series = [SourceObject(name=n) for n in ('rain', 'pet')]
    data = [SourceObject(Data=SourceObject(TimeSeries=t), DataInformation=None) for t in series]
    current = SourceObject(Name='Dry')
    item = SourceObject(InputSets=[SourceObject(Name='Base')], DataSource=SourceObject(Data=data))
    usage = SourceObject(ReflectedItem=object())
    group = SourceObject(InputSetItems=[item], GetInputSetItem=lambda s: item if s is current else None,
                         DataDetails=[SourceObject(Name='rain', Usages=[usage])])
    manager = SourceObject(DataGroups=[group], GetUsedTimeSeries=lambda s, reflected: series[column])
    variables = {
        'network': SourceObject(InputSets=[current], DataManager=manager, FunctionManager=SourceObject(Functions=[])),
        'find_owner': lambda usage: ['runoff', 0, 'A'], 'property_of': lambda usage: 'pet', 'path_of': lambda g: 'rain'}
    exec(veneer.bundle_scripts.USES_SCRIPT % "'Dry'", variables)
    assert variables['result'] == [['time series', 'runoff', 0, 'A', 'pet', 'rain/rain', same, '0/0']]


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
    stub.answered_by_all = {'pet'}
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
        'scenario': 'Scenario 1', 'input_set': 'Default Input Set', 'analysis_type': stub.analysis[0],
        'start_date': '2007-01-01', 'end_date': '2007-01-03',
        'time_step': 'Daily', 'timestep_seconds': 86400, 'warnings': []}


@pytest.mark.parametrize('query', ['tabulate_input_values', 'tabulate_inputs', 'get_functions'])
def test_a_failed_query_stops_the_export(stub, tmp_path, query):
    stub.fail(query)
    with pytest.raises(BundleError, match=query):
        extract(stub, tmp_path)


def test_unsupported_nodes_do_not_stop_the_export(stub, tmp_path):
    stub.add_node('Dam', icon='/resources/StorageNodeModel')
    extract(stub, tmp_path)          # reported by the importer from network.json
    assert 'Dam' in (tmp_path/'network.json').read_text()


# --- Uses of time series and functions


def test_a_series_recorded_twice_on_one_input_is_one_use(stub, tmp_path):
    stub.runoff[1].series['pet'] = [(RAIN, 'rain'), (RAIN, 'rain')]
    extract(stub, tmp_path)
    assert set(read(tmp_path, 'rr-inputs-M')['pet']) == {'/dataSources/rain/Default Input Set/rain'}


def test_two_series_of_one_name_are_told_apart_by_folder(stub, tmp_path):
    stub.series['rain2'] = {'rain': [0.0, 0.0, 0.0]}
    stub.move_source('rain', 'North/rain'); stub.move_source('rain2', 'South/rain')
    stub.runoff[1].series['pet'] = [(RAIN, 'rain'), ('rain2', 'rain')]
    with pytest.raises(BundleError, match='several time series apply: North/rain/rain, South/rain/rain'):
        extract(stub, tmp_path)


def test_two_series_that_look_the_same_are_still_two(stub, tmp_path):
    stub.series['rain2'] = {'rain': [0.0, 0.0, 0.0]}
    stub.move_source('rain', 'North/rain'); stub.move_source('rain2', 'North/rain')
    stub.links[0].series = {'link.RainFall': [(RAIN, 'rain'), ('rain2', 'rain')]}
    with pytest.raises(BundleError, match='RainFall of link 1: several time series'):
        extract(stub, tmp_path)


def test_scripts_name_series_with_their_folders(stub, tmp_path):
    extract(stub, tmp_path)
    script = next(s for s in stub.model.scripts if 'find_owner' in s)
    assert 'path_of(group)' in script and 'folder.Parent' in script


def _leftover(element, prop, name='rain/rain', what='time series', identifier=None):
    return [what, 'replaced', -1, element, prop, name, True, identifier or name]


def test_uses_left_by_replaced_models_are_not_exported_with_a_warning(stub, tmp_path, caplog):
    stub.other_uses = [_leftover('unit %d' % i, 'pet') for i in range(200)] + [
        _leftover('old model', 'k', '$f', 'function'), _leftover('old model', 'pet', identifier='another')]
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 3                        # one for each series or function
    assert all('left over from models that have been replaced; not exported' in m for m in messages)
    assert '200 uses of time series rain/rain' in messages[0]
    assert 'pet of unit 0, pet of unit 1, pet of unit 2, ...' in messages[0] and 'unit 3' not in messages[0]
    assert '1 use of function $f' in messages[1] and 'k of old model' in messages[1]
    assert warnings_of(tmp_path) == {'leftovers': ['rain/rain', '$f']}


def test_uses_that_an_unrecognised_plugin_might_have_are_left_out_with_a_warning(stub, tmp_path, caplog):
    stub.start_changes = [['plugin', 'Example.Totaliser', 'Example.Plugin']]
    stub.other_uses = [
        ['time series', 'unsure', -1, 'old model', 'pet', 'rain/rain', True],
        ['time series', 'plugin', -1, 'Example.Totaliser', 'Demand', 'rain/demand', True],
        ['function', 'plugin', -1, 'Example.Totaliser', 'Factor', '$f', True]]
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 4 and all('not exported' in m for m in messages[1:])
    assert 'pet of old model' in messages[1] and 'might use' in messages[1]
    assert warnings_of(tmp_path) == {
        'unrecognised_plugins': ['Example.Totaliser (Example.Plugin)'], 'possible_leftovers': ['rain/rain'],
        'plugin_inputs': ['rain/demand', '$f']}


def test_leftovers_do_not_hide_other_problems(stub, tmp_path):
    stub.other_uses = [_leftover('old model', 'pet'), ['function', 'other', -1, 'node Weir', 'Level', '$g', True]]
    with pytest.raises(BundleError, match='1 problem.*Level of node Weir') as e:
        extract(stub, tmp_path)
    assert 'old model' not in str(e.value)


def test_nothing_changes_or_advises_changing_the_uses_in_a_project():
    text = ''.join(Path(m.__file__).read_text(encoding='utf-8') for m in (veneer.bundle, veneer.bundle_scripts))
    assert 'RemoveUsage' not in text and 'clear_leftover' not in text


# The script that says which object each use is on, run here on stand-ins for Source's objects

class SourceObject:
    type_name = None

    def __init__(self, type_name=None, **attributes):
        self.type_name = type_name or self.type_name
        self.__dict__.update(attributes)

    # The assembly its type is from: its name, file and company. Worked out from the type if not given
    assembly = location = None
    company = 'by assembly'
    interfaces = ()
    base_type = None

    def GetType(self):
        name = self.assembly or self.type_name.split('.')[0]
        own = name.split('.')[0] in ('RiverSystem', 'TIME', 'Source')
        location = 'C:\\Source\\%s%s.dll' % ('' if own else 'Plugins\\', name) if self.location is None else self.location
        company = ('Maker' if own else 'Someone else') if self.company == 'by assembly' else self.company

        def attributes(kind, inherit):
            assert kind is CompanyAttribute
            return [] if company is None else [SourceObject(Company=company)]
        return SourceObject(FullName=self.type_name, BaseType=self.base_type,
                            GetInterfaces=lambda: [SourceObject(Name=n.split('.')[-1], FullName=n) for n in self.interfaces],
                            Assembly=SourceObject(GetName=lambda: SourceObject(Name=name), Location=location,
                                                  GetCustomAttributes=attributes))


class CompanyAttribute:
    '''Stands for .NET's AssemblyCompanyAttribute.'''


@pytest.fixture(autouse=True)
def reflection(monkeypatch):
    '''What the scripts import from .NET to tell whose a type is.'''
    for name, contents in (('System', {'__path__': []}), ('System.Reflection', {'AssemblyCompanyAttribute': CompanyAttribute})):
        module = types.ModuleType(name)
        module.__dict__.update(contents)
        monkeypatch.setitem(sys.modules, name, module)


class Runoff(SourceObject):
    type_name = 'TIME.Models.RainfallRunoff.SimHyd.SimHydCs'


class Routing(SourceObject):
    type_name = 'RiverSystem.Flow.StorageRouting'


class NodeModel(SourceObject):
    type_name = 'RiverSystem.Nodes.Confluence.ConfluenceNodeModel'


class Gauge(NodeModel):
    type_name = 'RiverSystem.Nodes.Gauge.GaugeNodeModel'


# What every scenario has in Source 6.10: two that are saved with it, and those that Source adds itself
SOURCE_PLUGIN_MODELS = ['RiverSystem.' + name for name in (
    'ScenarioSets.RecorderSets.RecorderSetManager', 'ScenarioExplorer.ParameterSet.ParameterSetManager',
    'Utils.RecorderPlugin', 'SnapshotManagement.ScenarioSnapshotManager', 'Results.ResultsExporter',
    'Operations.TabularColumnFormatting.TabularEditor.Recording.OperationsDynamicRecorderSet',
    'Management.ExpressionBuilder.CustomFunctionProvider', 'Catchments.ReportingRegionDataCollector',
    'Metadata.RunMetaDataCollector', 'Metadata.Calibration.CalibrationRunResultsCollector',
    'Metadata.UI.RunLog.RunLogCollector', 'Nodes.MultiConnector.Managers.MultiConnectorManager',
    'Simulation.AnalysisTypes.CalibrationObjectiveElementsRecorderSetSource',
)] + ['Source.Debugger.DebuggerConfigurationManager']


class CatchmentConstituents(SourceObject):
    type_name = 'RiverSystem.Constituents.CatchmentElementConstituentData'


class SourceScenario:
    """One catchment, functional unit and link, and two nodes."""

    def __init__(self):
        self.unit = SourceObject('RiverSystem.Catchments.StandardFunctionalUnit', rainfallRunoffModel=Runoff(),
                                 definition=SourceObject(Name='Forest'))
        self.catchment = SourceObject('RiverSystem.Catchments.Catchment', DisplayName='A', CatchmentModels=[],
                                      FunctionalUnits=[self.unit])
        self.link = SourceObject('RiverSystem.Link', DisplayName='link 1', FlowRouting=Routing(),
                                 PluginDataModels=[], GroundWaterModels=[])
        self.nodes = [SourceObject('RiverSystem.Node', Name=n, NodeModel=m, FlowPartitioning=None)
                      for n, m in (('Top', NodeModel()), ('Outlet', Gauge()))]
        self.nodes[1].NodeModel.ForecastModel = SourceObject('RiverSystem.Operations.ForecastModels.TrendForecastModel')
        self.plugins = [SourceObject(name) for name in SOURCE_PLUGIN_MODELS]
        self.elements = []

    def in_source(self, monkeypatch):
        """The scenario as the scripts see it, with the types they import."""
        def module(path, **contents):
            m = types.ModuleType(path)
            m.__dict__.update(contents)
            monkeypatch.setitem(sys.modules, path, m)
            return m
        # import A.B.C as C takes C from sys.modules, or as an attribute of A.B
        gauges = module('RiverSystem.Nodes.Gauge', GaugeNodeModel=Gauge, __path__=[])
        nodes = module('RiverSystem.Nodes', Gauge=gauges, __path__=[])
        constituents = module('RiverSystem.Constituents', CatchmentElementConstituentData=CatchmentConstituents, __path__=[])
        module('RiverSystem', AbstractFlowRouting=Routing, NodeModel=NodeModel, Nodes=nodes, Constituents=constituents,
               __path__=[])
        models = module('TIME.Models', RainfallRunoffModel=Runoff, __path__=[])
        module('TIME', Models=models, __path__=[])
        for path, value in (('RiverSystem.AbstractFlowRouting', Routing), ('RiverSystem.NodeModel', NodeModel),
                            ('RiverSystem.Constituents.CatchmentElementConstituentData', CatchmentConstituents),
                            ('RiverSystem.Nodes.Gauge.GaugeNodeModel', Gauge), ('TIME.Models.RainfallRunoffModel', Runoff)):
            monkeypatch.setitem(sys.modules, path, value)

        network = SourceObject(
            Nodes=self.nodes, Links=[self.link], Catchments=[self.catchment],
            FunctionManager=SourceObject(Variables=[]), ConstituentsManagement=SourceObject(Elements=self.elements))
        return SourceObject('RiverSystem.RiverSystemScenario', Network=network, AllPluginDataModels=self.plugins)

    def owner(self, target, monkeypatch, name=None):
        """What the script says of a use of a time series on target."""
        variables = {'scenario': self.in_source(monkeypatch)}
        exec(veneer.bundle_scripts.OWNERS_SCRIPT, variables)
        return variables['find_owner'](SourceObject(Name=name, ReflectedItem=SourceObject(TargetObject=target)))


@pytest.fixture
def scenario():
    return SourceScenario()


def test_uses_on_the_model_have_an_owner(scenario, monkeypatch):
    assert scenario.owner(scenario.unit.rainfallRunoffModel, monkeypatch) == ['runoff', 0, 'A / Forest']
    assert scenario.owner(scenario.link.FlowRouting, monkeypatch) == ['routing', 0, 'link 1']
    assert scenario.owner(scenario.link, monkeypatch) == ['link', 0, 'link 1']
    assert scenario.owner(scenario.nodes[1].NodeModel, monkeypatch) == ['gauge', 1, 'node Outlet']
    assert scenario.owner(scenario.nodes[0].NodeModel, monkeypatch) == ['other', -1, 'node Top']


@pytest.mark.parametrize('model', [Runoff, Routing])
def test_a_model_no_element_has_was_replaced(scenario, monkeypatch, model):
    assert scenario.owner(model(), monkeypatch, 'A - Forest:Rain') == ['replaced', -1, 'A - Forest:Rain']
    assert scenario.owner(model('Plugin.Model'), monkeypatch)[0] == 'replaced'


@pytest.mark.parametrize('target', [NodeModel(), Gauge(), SourceObject('Some.Thing')])
def test_any_other_object_no_element_has_is_not_called_replaced(scenario, monkeypatch, target):
    kind, position, name = scenario.owner(target, monkeypatch)
    assert (kind, position) == ('other', -1) and target.type_name in name


def _weir(routing=None):
    reach = SourceObject('RiverSystem.WeirUpstreamReach', FlowRouting=routing or Routing())
    return NodeModel('RiverSystem.Nodes.WeirNodeModel', UpstreamReach=reach)


def test_the_reach_upstream_of_a_weir_is_part_of_the_model(scenario, monkeypatch):
    weir = scenario.nodes[0].NodeModel = _weir()
    for target in (weir.UpstreamReach, weir.UpstreamReach.FlowRouting):
        kind, _, name = scenario.owner(target, monkeypatch)
        assert kind == 'other' and 'node Top' in name
    assert scenario.owner(Routing(), monkeypatch)[0] == 'replaced'


def _change(*path):
    def change(scenario, maker):
        target = scenario
        for name in path[:-1]:
            target = target[name] if isinstance(name, int) else getattr(target, name)
        target.type_name = maker + path[-1]
    return change


# Types that could hold a model, in places where a plugin's type counts as unknown too
UNKNOWN_FROM_ANYONE = [
    _change('unit', 'Unit'), _change('link', 'Link'), _change('catchment', 'Catchment'),
    _change('nodes', 0, 'Node'), _change('nodes', 0, 'NodeModel', 'Weir'),
    lambda s, maker: setattr(s.nodes[0], 'NodeModel', _weir(Routing(maker + 'Wrapper'))),
    lambda s, maker: setattr(s.nodes[0], 'FlowPartitioning', SourceObject(maker + 'Partitioning')),
    lambda s, maker: setattr(s.nodes[1].NodeModel, 'ForecastModel', SourceObject(maker + 'Forecast'))]
UNKNOWN_UNLESS_A_PLUGINS = [
    _change('link', 'FlowRouting', 'Wrapper'), _change('unit', 'rainfallRunoffModel', 'Wrapper'),
    lambda s, maker: s.catchment.CatchmentModels.append(SourceObject(maker + 'CatchmentModel')),
    lambda s, maker: s.link.PluginDataModels.append(SourceObject(maker + 'LinkData')),
    lambda s, maker: s.link.GroundWaterModels.append(SourceObject(maker + 'Groundwater'))]


@pytest.mark.parametrize('maker, change', [('RiverSystem.Unlisted.', c) for c in UNKNOWN_FROM_ANYONE + UNKNOWN_UNLESS_A_PLUGINS] + [
    ('Plugin.', c) for c in UNKNOWN_FROM_ANYONE])
@pytest.mark.parametrize('model', [Runoff, Routing])
def test_a_model_an_unknown_type_could_hold_is_not_called_replaced(scenario, monkeypatch, maker, change, model):
    change(scenario, maker)
    kind, _, name = scenario.owner(model(), monkeypatch, 'A - Forest:Rain')
    assert kind == 'other' and 'A - Forest:Rain' in name and maker in name


@pytest.mark.parametrize('change', UNKNOWN_UNLESS_A_PLUGINS)
@pytest.mark.parametrize('model', [Runoff, Routing])
def test_a_model_that_a_plugins_model_on_an_element_could_hold_may_be_left_over(scenario, monkeypatch, change, model):
    change(scenario, 'Plugin.')
    assert scenario.owner(model(), monkeypatch, 'A - Forest:Rain') == ['unsure', -1, 'A - Forest:Rain']
    # Nothing is known of what an unlisted type of Source's own holds, whatever plugins there are
    scenario.nodes[0].FlowPartitioning = SourceObject('RiverSystem.Unlisted')
    assert scenario.owner(model(), monkeypatch, 'A - Forest:Rain')[0] == 'other'


@pytest.mark.parametrize('change', UNKNOWN_FROM_ANYONE[:3])
def test_another_object_of_a_plugin_with_a_type_of_element_stops_the_export(scenario, monkeypatch, change):
    change(scenario, 'Plugin.')
    assert scenario.owner(SourceObject('Plugin.Part'), monkeypatch, 'Part')[0] == 'other'


@pytest.mark.parametrize('assembly, kind', [('Example.Plugins', 'unsure'), ('RiverSystem.Example', 'other')])
def test_leftovers_beside_an_unknown_model(scenario, monkeypatch, assembly, kind):
    scenario.unit.rainfallRunoffModel = Runoff('Example.Plugins.WetPlainModel', assembly=assembly)
    assert scenario.owner(scenario.unit.rainfallRunoffModel, monkeypatch)[0] == 'runoff'
    assert scenario.owner(Runoff(), monkeypatch, 'A - Forest:Rain')[0] == kind


@pytest.mark.parametrize('model', [Runoff, Routing])
def test_a_model_that_only_a_plugin_of_the_scenario_could_hold_is_not_a_problem(scenario, monkeypatch, model):
    scenario.plugins.append(SourceObject('Plugin.ScenarioData'))
    assert scenario.owner(model(), monkeypatch, 'A - Forest:Rain') == ['unsure', -1, 'A - Forest:Rain']
    data = SourceObject('Plugin.LinkData')
    scenario.link.PluginDataModels.append(data)
    assert scenario.owner(model(), monkeypatch, 'A - Forest:Rain') == ['unsure', -1, 'A - Forest:Rain']
    assert scenario.owner(data, monkeypatch, 'Data') == ['plugin', -1, 'Data']


@pytest.mark.parametrize('place', ['link', 'catchment'])
def test_a_use_on_an_elements_plugin_belongs_to_the_plugin(scenario, monkeypatch, place):
    plugin = SourceObject('Example.Plugins.Leak', assembly='Example.Plugins')
    (scenario.link.PluginDataModels if place == 'link' else scenario.catchment.CatchmentModels).append(plugin)
    assert scenario.owner(plugin, monkeypatch, 'Leak')[0] == 'plugin'
    part = SourceObject('Example.Plugins.LeakTable', assembly='Example.Plugins')
    assert scenario.owner(part, monkeypatch, 'Table')[0] == 'plugin'


@pytest.mark.parametrize('place', ['link', 'catchment'])
def test_a_use_on_an_elements_model_of_source_itself_stops_the_export(scenario, monkeypatch, place):
    model = SourceObject('RiverSystem.Example.Leak', assembly='RiverSystem.Example')
    (scenario.link.PluginDataModels if place == 'link' else scenario.catchment.CatchmentModels).append(model)
    assert scenario.owner(model, monkeypatch, 'Leak')[0] == 'other'


def test_other_objects_of_source_itself_do_not_belong_to_a_model_it_has_added(scenario, monkeypatch):
    new = SourceObject('RiverSystem.NewThing')           # as in a version of Source with other names
    scenario.plugins.append(new)
    assert scenario.owner(new, monkeypatch, 'New')[0] == 'plugin'
    assert scenario.owner(SourceObject('RiverSystem.Unusual'), monkeypatch)[0] == 'other'


def test_what_belongs_to_a_plugin_of_the_scenario_is_told_apart(scenario, monkeypatch):
    data = SourceObject('Plugin.ScenarioData')
    scenario.plugins.append(data)
    part = SourceObject('Plugin.Part')
    assert scenario.owner(data, monkeypatch, 'Data')[0] == scenario.owner(part, monkeypatch, 'Part')[0] == 'plugin'
    assert scenario.owner(SourceObject('Another.Part'), monkeypatch)[0] == 'other'
    assert scenario.owner(scenario.nodes[0], monkeypatch)[0] == 'other'
    # One on a link doesn't change that
    scenario.link.PluginDataModels.append(SourceObject('Plugin.LinkData'))
    assert scenario.owner(part, monkeypatch, 'Part')[0] == 'plugin'
    # The part could be of the node's model instead
    scenario.nodes[0].NodeModel = NodeModel('Plugin.Weir')
    assert scenario.owner(data, monkeypatch, 'Data')[0] == 'plugin'
    assert scenario.owner(part, monkeypatch, 'Part')[0] == 'other'


@pytest.mark.parametrize('name', [
    'LinkGWFluxModel', 'LinkGWHeadsModel', 'LinkGWNumericalModel', 'LinkGWSaturatedConnectionModel',
    'LinkGWUnsaturatedConnectionModel'])
def test_a_groundwater_model_of_source_itself_does_not_hide_leftovers(scenario, monkeypatch, name):
    scenario.link.GroundWaterModels.append(SourceObject('RiverSystem.GWSWLink.' + name))
    assert scenario.owner(Runoff(), monkeypatch)[0] == 'replaced'


def _constituent_element(generation=None, filter_model=None, name='A'):
    """What a catchment has for constituents: one functional unit with one constituent and source."""
    source = SourceObject(GenerationModel=generation, FilterModel=filter_model)
    models = SourceObject(ConstituentSources=[source], Constituent=SourceObject(Name='TSS'))
    return CatchmentConstituents(DisplayName=name, FunctionalUnitData=[
        SourceObject(ConstituentModels=[models], DisplayName='Forest')])


def _in_stream_element(model=None, played=(), name='link 1'):
    tss = SourceObject(Name='TSS')
    for value in played:
        value.Constituent = tss
    return SourceObject('RiverSystem.Constituents.LinkElementConstituentData', DisplayName=name, Data=SourceObject(
        ProcessingModels=[SourceObject(Model=model, Constituent=tss)], ConstituentPlayedValues=list(played)))


def test_a_runoff_model_a_generation_model_uses_is_not_called_replaced(scenario, monkeypatch):
    runoff = Runoff()
    generation = SourceObject('RiverSystem.Example.Generation', RainfallRunoffModel=runoff)
    scenario.elements = [_constituent_element(generation)]
    assert scenario.owner(runoff, monkeypatch)[0] == 'other'
    generation.RainfallRunoffModel = scenario.unit.rainfallRunoffModel
    assert scenario.owner(scenario.unit.rainfallRunoffModel, monkeypatch) == ['runoff', 0, 'A / Forest']


def test_constituent_models_are_told_apart_from_the_rest(scenario, monkeypatch):
    generation = SourceObject('RiverSystem.Example.Generation', RainfallRunoffModel=scenario.unit.rainfallRunoffModel)
    removal = SourceObject('RiverSystem.Example.Removal')
    decay, played = SourceObject('RiverSystem.Example.Decay'), SourceObject('RiverSystem.Example.Played')
    scenario.elements = [_constituent_element(generation, removal), _in_stream_element(decay, [played])]
    for target in (generation, removal):
        assert scenario.owner(target, monkeypatch) == ['constituent', -1, 'constituents of A / Forest / TSS']
    for target in (decay, played):
        assert scenario.owner(target, monkeypatch) == ['constituent', -1, 'constituents of link 1 / TSS']


GENERATION, FILTERS = ['RiverSystem.Catchments.Models.Contaminant%sModels.' % n for n in ('Generation', 'Filtering')]
KNOWN_FILTER = FILTERS + 'PassThroughFilter'


class Generation(SourceObject):
    type_name = GENERATION + 'EmcDwcCGModel'
    base_type = SourceObject(FullName='RiverSystem.Catchments.Models.BaseConstituentGenerationModel', BaseType=None)


class Filter(SourceObject):
    type_name = FILTERS + 'PercentageRemovalFilter'
    base_type = SourceObject(FullName='RiverSystem.Catchments.Models.BaseFilteringModel', BaseType=None)


class InStream(SourceObject):
    type_name = 'RiverSystem.Quality.SourceSinkModels.LinkConstituentDecayModel'
    base_type = SourceObject(FullName='RiverSystem.SourceSinkModel', BaseType=None)


@pytest.fixture
def constituents(scenario):
    """The scenario, with a generation, a filter and an in-stream model that Source is known to have."""
    scenario.elements = [_constituent_element(Generation(), Filter()), _in_stream_element(InStream())]
    return scenario


@pytest.mark.parametrize('model', [Generation, Filter])
def test_a_constituent_model_that_nothing_has_was_replaced(constituents, monkeypatch, model):
    assert constituents.owner(model(), monkeypatch, 'Load') == ['replaced', -1, 'Load']
    source, = constituents.elements[0].FunctionalUnitData[0].ConstituentModels[0].ConstituentSources
    in_use = source.GenerationModel if model is Generation else source.FilterModel
    assert constituents.owner(in_use, monkeypatch)[0] == 'constituent'


def test_an_in_stream_model_that_nothing_has_stops_the_export(constituents, monkeypatch):
    # Source keeps copies of these for a run, which the script doesn't look for
    assert constituents.owner(InStream(), monkeypatch, 'Decay')[0] == 'other'


def _add_constituent_model(place, type_name):
    def change(scenario):
        catchment, link = scenario.elements
        source, = catchment.FunctionalUnitData[0].ConstituentModels[0].ConstituentSources
        if place == 'in-stream':
            link.Data.ProcessingModels[0].Model = InStream(type_name)
        else:
            setattr(source, place, SourceObject(type_name))
    return change


@pytest.mark.parametrize('change', [
    _add_constituent_model(place, 'RiverSystem.Unlisted') for place in ('GenerationModel', 'FilterModel', 'in-stream')] + [
    lambda s: setattr(s.elements[1], 'type_name', 'RiverSystem.UnlistedData'),
    lambda s: setattr(s.elements[1], 'type_name', 'Plugin.Data'),
    lambda s: setattr(s.nodes[0], 'NodeModel', NodeModel('RiverSystem.Unlisted'))])
@pytest.mark.parametrize('model', [Generation, Filter])
def test_a_constituent_model_that_an_unknown_type_could_hold_stops_the_export(constituents, monkeypatch, change, model):
    change(constituents)
    kind, _, name = constituents.owner(model(), monkeypatch, 'Load')
    assert kind == 'other' and 'Load' in name and 'might use it' in name


@pytest.mark.parametrize('place', ['GenerationModel', 'FilterModel', 'in-stream'])
@pytest.mark.parametrize('model', [Generation, Filter, Runoff, Routing])
def test_a_model_that_a_plugins_constituent_model_could_hold_may_be_left_over(constituents, monkeypatch, place, model):
    _add_constituent_model(place, 'Plugin.Model')(constituents)
    assert constituents.owner(model(), monkeypatch, 'Load') == ['unsure', -1, 'Load']


def test_a_plugin_elsewhere_could_hold_a_constituent_model(constituents, monkeypatch):
    constituents.link.PluginDataModels.append(SourceObject('Plugin.LinkData'))
    assert constituents.owner(Generation(), monkeypatch, 'Load') == ['unsure', -1, 'Load']


def test_unlisted_constituent_models_do_not_change_what_is_said_of_runoff(constituents, monkeypatch):
    _add_constituent_model('GenerationModel', 'RiverSystem.Unlisted')(constituents)
    assert constituents.owner(Runoff(), monkeypatch, 'Rain') == ['replaced', -1, 'Rain']


@pytest.mark.parametrize('maker, kind', [('Plugin.', 'unsure'), ('RiverSystem.', 'replaced')])
@pytest.mark.parametrize('model', [Runoff, Routing])
def test_a_plugins_type_of_constituent_data_could_hold_a_runoff_model(constituents, monkeypatch, maker, kind, model):
    constituents.elements[1].type_name = maker + 'Data'
    assert constituents.owner(model(), monkeypatch, 'Rain') == [kind, -1, 'Rain']


def test_whose_a_constituent_model_is_is_asked_once_for_each_type(constituents, monkeypatch):
    class OfOneType(SourceObject):
        asked = 0

        def GetType(self):
            return the_type
    the_type = SourceObject('Example.Plugins.PondDecay').GetType()
    attributes = the_type.Assembly.GetCustomAttributes

    def count(*args):
        OfOneType.asked += 1
        return attributes(*args)
    the_type.Assembly.GetCustomAttributes = count
    constituents.elements += [_constituent_element(OfOneType(), OfOneType(), 'B') for _ in range(5)]
    assert constituents.owner(Runoff(), monkeypatch, 'Rain')[0] == 'unsure'
    assert OfOneType.asked == 1


# --- What the export asks of every model

FLOW_MODIFIER = 'RiverSystem.Catchments.Models.IConstituentFilterModelFlowModifier'


def _model_facts(scenario, monkeypatch):
    variables = {'scenario': scenario.in_source(monkeypatch)}
    exec(veneer.bundle_scripts.MODEL_FACTS_SCRIPT, variables)
    return variables['result']


def test_the_types_of_all_models_are_given_with_whose_they_are(scenario, monkeypatch):
    scenario.link.FlowRouting = Routing('Example.Plugins.SlowReachRouting')
    scenario.elements = [
        _constituent_element(SourceObject('Example.Plugins.PondDecay'), SourceObject('RiverSystem.Example.Removal')),
        _constituent_element(name='B'), _in_stream_element(SourceObject('Example.Plugins.Settling')),
        _in_stream_element(), _in_stream_element(SourceObject('Example.Plugins.Settling'), name='link 2')]
    facts = _model_facts(scenario, monkeypatch)
    assert sorted(facts['types']) == [
        ['Example.Plugins.PondDecay', False], ['Example.Plugins.Settling', False],
        ['Example.Plugins.SlowReachRouting', False], ['RiverSystem.Example.Removal', True],
        ['TIME.Models.RainfallRunoff.SimHyd.SimHydCs', True]]
    assert facts['filters'] == [['RiverSystem.Example.Removal', True, 'A / Forest / TSS', False]]


def test_elements_without_models_have_no_facts(scenario, monkeypatch):
    scenario.link.FlowRouting = scenario.unit.rainfallRunoffModel = None
    assert _model_facts(scenario, monkeypatch) == {'types': [], 'filters': [], 'unread': [], 'members': []}


@pytest.mark.parametrize('interfaces, changes', [
    ((), False), (('Example.IOther', FLOW_MODIFIER), True),
    (('Example.IConstituentFilterModelFlowModifier',), False)])
def test_a_filter_that_changes_flow_is_found_by_its_interface(scenario, monkeypatch, interfaces, changes):
    wetland = SourceObject('Example.Plugins.Wetland', interfaces=interfaces)
    scenario.elements = [_constituent_element(filter_model=wetland, name='Mill Creek')]
    assert _model_facts(scenario, monkeypatch)['filters'] == [
        ['Example.Plugins.Wetland', False, 'Mill Creek / Forest / TSS', changes]]


@pytest.mark.parametrize('empty', ['FunctionalUnitData', 'ConstituentModels', 'ConstituentSources', 'Data', 'ProcessingModels'])
def test_a_project_with_nothing_for_constituents_has_no_filters(scenario, monkeypatch, empty):
    catchment, link = _constituent_element(), _in_stream_element()
    models = catchment.FunctionalUnitData[0].ConstituentModels[0]
    for holder in (catchment, catchment.FunctionalUnitData[0], models, link, link.Data):
        if empty in vars(holder):
            setattr(holder, empty, None)
    scenario.elements = [catchment, link]
    facts = _model_facts(scenario, monkeypatch)
    assert facts['filters'] == facts['unread'] == [] and len(facts['types']) == 2
    assert scenario.owner(Runoff(), monkeypatch)[0] == 'replaced'


@pytest.mark.parametrize('missing', ['Data', 'ProcessingModels'])
def test_in_stream_models_that_source_names_differently_are_reported(scenario, monkeypatch, missing):
    scenario.elements = [_constituent_element(), _in_stream_element(), _in_stream_element(), _in_stream_element()]
    for element in scenario.elements[1:3]:
        delattr(element if missing == 'Data' else element.Data, missing)
    assert _model_facts(scenario, monkeypatch)['unread'] == ['RiverSystem.Constituents.LinkElementConstituentData']


def test_sources_filter_that_does_nothing_is_not_passed_over_if_it_changes_flow(scenario, monkeypatch):
    scenario.elements = [_constituent_element(filter_model=SourceObject(KNOWN_FILTER, interfaces=[FLOW_MODIFIER]))]
    assert _model_facts(scenario, monkeypatch)['filters'] == [[KNOWN_FILTER, True, 'A / Forest / TSS', True]]


@pytest.mark.parametrize('type_name, assembly, listed', [
    (KNOWN_FILTER, None, False), ('Example.Plugins.PassThroughFilter', None, True),
    (KNOWN_FILTER, 'Example.Plugins', True), (FILTERS + 'PercentageRemovalFilter', None, True)])
def test_sources_filter_that_does_nothing_is_left_out(scenario, monkeypatch, type_name, assembly, listed):
    scenario.elements = [_constituent_element(filter_model=SourceObject(type_name, assembly=assembly)),
                         _constituent_element(filter_model=SourceObject(KNOWN_FILTER), name='B')]
    found = _model_facts(scenario, monkeypatch)['filters']
    assert [f[0] for f in found] == ([type_name] if listed else [])


@pytest.mark.parametrize('missing', ['FilterModel', 'ConstituentSources', 'ConstituentModels', 'FunctionalUnitData'])
def test_filters_are_never_passed_over_if_source_names_them_differently(scenario, monkeypatch, missing):
    element = _constituent_element()
    unit, = element.FunctionalUnitData
    models, = unit.ConstituentModels
    holder = next(x for x in (element, unit, models, models.ConstituentSources[0]) if missing in vars(x))
    delattr(holder, missing)
    scenario.elements = [element]
    with pytest.raises(AttributeError, match=missing):
        _model_facts(scenario, monkeypatch)


# --- What Source changes when a run starts

@pytest.mark.parametrize('change, words', [
    (['typed', 'Dry', 3], ['input set Dry', '3 changes typed in it', 'Choose another input set']),
    (['typed', 'Dry', 1], ['1 change typed in it']),
    (['file', 'Dry', 2], ['input set Dry', '2 changes read from a file', 'Choose another input set']),
    (['missing', 'Dry', 0], ['input set Dry', "file can't be found", 'Choose another input set']),
    (['unreadable', 'Dry', 0], ['input set Dry', "changes can't be read", 'Choose another input set']),
    (['typed', 'Base', 2], ['input set Base', 'which Dry inherits from', '2 changes']),
    (['missing', 'Base', 0], ['input set Base', 'which Dry inherits from', "file can't be found"]),
    (['snapshot', '', 0], ['snapshot']),
    (['operations', '', 0], ['operations']),
    (['catchment', 'Upper', 'Example.Model'], ['catchment Upper', 'Example.Model', 'flow', 'remove']),
    (['catchment', 'Upper', 'Example.Model'], ['(Example.Model, part of Source itself)']),
    (['link', 'Reach 1', 'Example.Model'], ['link Reach 1', '(Example.Model, part of Source itself)', 'remove']),
    (['groundwater', 'Reach 1', 'Some.LinkFlux'], [
        'link Reach 1', 'groundwater', '(Some.LinkFlux, part of Source itself)', 'flow', 'remove']),
    (['plugin groundwater', 'Reach 1', 'Some.LinkFlux'], [
        'link Reach 1', 'groundwater', '(Some.LinkFlux, from a plugin)', 'flow', 'remove'])])
def test_changes_source_makes_when_a_run_starts_stop_the_export(stub, tmp_path, change, words):
    stub.input_sets = ['Base', 'Dry']; stub.selected = 'Dry'; stub.start_changes = [change]
    with pytest.raises(BundleError) as e:
        extract(stub, tmp_path)
    assert all(w.lower() in str(e.value).lower() for w in words), str(e.value)


def test_unrecognised_plugins_give_a_warning(stub, tmp_path, caplog):
    stub.start_changes = [['plugin', 'Example.Totaliser', 'Example.Plugin']]*3 + [['plugin', 'Other.Model', 'Other']]
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    message, = [r.getMessage() for r in caplog.records]
    names = ['Example.Totaliser (Example.Plugin)', 'Other.Model (Other)']
    assert all(message.count(n) == 1 for n in names) and 'the flows in Ockwa may differ from Source' in message
    assert warnings_of(tmp_path) == {'unrecognised_plugins': names}
    assert (tmp_path/'input_series.csv.gz').exists()


def test_a_plugin_does_not_hide_a_change_with_a_known_effect(stub, tmp_path):
    stub.start_changes = [['plugin', 'Example.Totaliser', 'Example.Plugin'], ['groundwater', 'Reach 1', 'Example.Model']]
    with pytest.raises(BundleError, match='link Reach 1'):
        extract(stub, tmp_path)


def test_plugins_on_links_and_catchments_give_warnings(stub, tmp_path, caplog):
    stub.start_changes = [['plugin on link', 'Long Reach', 'Example.Plugins.Leak'],
                          ['plugin on link', 'Far Reach', 'Example.Plugins.Leak'],
                          ['plugin on catchment', 'Upper Creek', 'Example.Plugins.Dam']]
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {
        'plugins_on_links': ['Long Reach', 'Far Reach'],
        'plugins_on_catchments': ['Upper Creek'],
        'plugin_types_on_elements': ['Example.Plugins.Leak', 'Example.Plugins.Dam']}
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 3 and messages[0].endswith('downstream may differ from Source. They are: Long Reach, Far Reach')


def test_only_the_elements_that_have_a_plugin_are_warned_of(stub, tmp_path):
    stub.start_changes = [['plugin on catchment', 'Upper Creek', 'Example.Plugins.Dam']]*2
    extract(stub, tmp_path)
    assert warnings_of(tmp_path) == {
        'plugins_on_catchments': ['Upper Creek'], 'plugin_types_on_elements': ['Example.Plugins.Dam']}


@pytest.mark.parametrize('kind', ['catchment', 'link', 'groundwater'])
def test_sources_own_models_on_elements_still_stop_the_export(stub, tmp_path, kind):
    stub.start_changes = [[kind, 'Long Reach', 'RiverSystem.Example'],
                          ['plugin on link', 'Far Reach', 'Example.Plugins.Leak']]
    with pytest.raises(BundleError, match='Long Reach') as e:
        extract(stub, tmp_path)
    assert 'Far Reach' not in str(e.value)


def test_a_plugin_on_a_link_is_not_listed_with_those_of_the_scenario(stub, tmp_path):
    stub.start_changes = [['plugin on link', 'Long Reach', 'Example.Plugins.Leak']]
    extract(stub, tmp_path)
    assert 'unrecognised_plugins' not in warnings_of(tmp_path)


@pytest.mark.parametrize('what', ['time series', 'function'])
def test_a_fed_plugin_on_a_link_only_warns(stub, tmp_path, what):
    stub.start_changes = [['plugin on link', 'Long Reach', 'Example.Plugins.Leak']]
    stub.other_uses = [[what, 'plugin', -1, 'Example.Plugins.Leak', 'Rate', 'Leak rate', True]]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path)['plugin_inputs'] == ['Leak rate']


def test_every_change_at_the_start_of_a_run_is_reported(stub, tmp_path):
    stub.start_changes = [['typed', DEFAULT, 1], ['snapshot', '', 0]]
    with pytest.raises(BundleError, match='1 change.*snapshot'):
        extract(stub, tmp_path)


def _reload(stub, dest):
    BundleExtractor(stub, str(dest), allow_changes_in_memory=True).extract_source_config()


def test_a_data_source_that_is_reloaded_for_a_run_stops_the_export_of_an_open_project(stub, tmp_path):
    stub.input_sets = [DEFAULT, 'Dry']; stub.reloads = ['Dry']
    extract(stub, tmp_path)                      # Source doesn't use that item here
    stub.reloads = [DEFAULT]
    with pytest.raises(BundleError, match='rain.*Reload it in Source.*turn off Reload on Run.*save the project, '
                                          'close Source.*project file') as e:
        extract(stub, tmp_path)
    assert 'csv' not in str(e.value)             # nor where its file is
    assert stub.events == []


def test_a_data_source_that_is_reloaded_for_a_run_is_reloaded_if_allowed(stub, tmp_path, caplog):
    stub.reloads = [DEFAULT]; stub.reload_values = {'rain': [4.0, 5.0, 6.0]}
    with caplog.at_level('INFO', logger='veneer.bundle'):
        _reload(stub, tmp_path)
    assert stub.events == ['reload 0']           # once, though it has two uses
    assert read(tmp_path, 'input_series')['/dataSources/rain/%s/rain' % DEFAULT].tolist() == [4.0, 5.0, 6.0]
    message, = [r.getMessage() for r in caplog.records if r.name == 'veneer.bundle']
    assert 'Reloaded' in message and 'rain' in message and 'csv' not in message


def test_only_exported_data_sources_that_reload_are_reloaded(stub, tmp_path, caplog):
    stub.series = dict([('unused', {'x': [0.0, 0.0, 0.0]})] + list(stub.series.items()))
    stub.reloads = [DEFAULT]
    _reload(stub, tmp_path/'a')
    assert stub.events == ['reload 1']
    stub.events.clear(); stub.reloads = None
    _reload(stub, tmp_path/'b')
    assert stub.events == []


@pytest.mark.parametrize('export', [extract, _reload])
def test_a_data_source_source_does_not_reload_is_left_alone(stub, tmp_path, export):
    stub.reloads = [DEFAULT]; stub.only_flagged = True          # Veneer still says it is set to reload
    export(stub, tmp_path)
    assert stub.events == [] and (tmp_path/'input_series.json').exists()


def test_the_summary_is_read_again_after_a_reload(stub, tmp_path):
    stub.reloads = [DEFAULT]
    listed = stub.data_sources
    def now():
        sources = listed()
        if not stub.events:                      # before the reload, another period
            for item in sources[0]['Items']:
                item['Details'][0]['TimeSeries']['EndDate'] = '01/02/2007 00:00:00'
        return sources
    stub.data_sources = now
    _reload(stub, tmp_path)


def test_series_matched_by_position_to_another_name_give_a_warning(stub, tmp_path, caplog):
    stub.reloads = [DEFAULT]; stub.reload_answer = ['reloaded', 2]
    with caplog.at_level('INFO', logger='veneer.bundle'):
        _reload(stub, tmp_path)
    record, = [r for r in caplog.records if r.name == 'veneer.bundle']
    assert record.levelname == 'WARNING' and 'rain' in record.getMessage() and '2 ' in record.getMessage()
    assert 'If ' in record.getMessage() and 'check' in record.getMessage()
    assert warnings_of(tmp_path) == {'matched_by_position': ['rain']}


@pytest.mark.parametrize('answer, words', [
    ('missing', "can't be found"), ('unreadable', "can't be read"), ('period', "doesn't cover"),
    ('other', 'not from a file')])
def test_a_data_source_that_cannot_be_reloaded_stops_the_export(stub, tmp_path, answer, words):
    stub.reloads = [DEFAULT]; stub.reload_answer = [answer, 0]
    with pytest.raises(BundleError, match='rain') as e:
        _reload(stub, tmp_path)
    assert words in str(e.value) and 'csv' not in str(e.value)


@pytest.mark.parametrize('answer', [None, ['new kind', 0]])
def test_an_unknown_answer_to_a_reload_stops_the_export(stub, tmp_path, answer):
    stub.reloads = [DEFAULT]; stub.reload_answer = answer
    with pytest.raises(BundleError, match='rain'):
        _reload(stub, tmp_path)


def test_changes_in_memory_are_allowed_only_on_request(stub, tmp_path):
    stub.reloads = [DEFAULT]
    with pytest.raises(BundleError, match='Reload on Run'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert stub.events == [] and not list(tmp_path.iterdir())
    write_bundle(stub, tmp_path/'m.zip', 'Mini', allow_changes_in_memory=True)
    assert stub.events == ['reload 0']


def _run_reload(monkeypatch, error=None, exists=True, flags=(True,), used=(True,), before=('rain',), names=('rain',),
                period=(1, 9), kind='FileCentralDataSource', interfaces=('IReloadOnRunDataSource',), match='ByPosition'):
    """Runs the script on a data source with a series for each flag. Returns its answer, and the reloads."""
    def series(name, start=1, end=9):
        return SourceObject(TimeSeries=SourceObject(name=name, Start=start, EffectiveEnd=end))
    data = [SourceObject(DataInformation=SourceObject(ReloadOnRun=f), Data=series(n)) for f, n in zip(flags, before)]
    info = SourceObject('Some.' + kind, interfaces=interfaces, FullFilePath='D:\\secret\\x.csv')
    item = SourceObject(DataSource=SourceObject(Data=data, SourceInformation=info))
    details = [SourceObject(AssociatedData=[d], Usages=['a use'] if u else []) for d, u in zip(data, used)]
    calls = []

    def reload(*args):
        calls.append(args + (info.ProjectPath,))
        if error:
            raise error
        periods = period if isinstance(period, list) else [period] * len(data)
        for d, name, flag, dates in zip(data, names, flags, periods):
            if flag:
                d.Data = series(name, *dates)
    input_set = SourceObject(Name='Dry', ParentInputSet=None)
    group = SourceObject(Name='rain', GetInputSetItem=lambda s: item if s is input_set else None, Reload=reload,
                         InputSetItems=[item], DataDetails=details, DataDetailsMatchMethod=match)
    scenario = SourceObject(
        RiverSystemProject=SourceObject(FullFilename='D:\\models\\Mini.rsproj'),
        CurrentConfiguration=SourceObject(StartDate=1, EndDate=9),
        Network=SourceObject(InputSets=[input_set], DataManager=SourceObject(DataGroups=[group])))
    system = SourceObject(File=SourceObject(Exists=lambda path: exists),
                          Path=SourceObject(GetDirectoryName=lambda path: path.rpartition('\\')[0]))
    monkeypatch.setitem(sys.modules, 'System', SourceObject(IO=system))
    monkeypatch.setitem(sys.modules, 'System.IO', system)
    variables = {'scenario': scenario}
    exec(veneer.bundle_scripts.USED_ITEMS_SCRIPT % repr('Dry'), variables)
    top, ((name, used_item, ignored, reloads),) = variables['result']
    assert (top, name, used_item, ignored) == ('Dry', 'rain', 0, [])
    exec(veneer.bundle_scripts.RELOAD_SCRIPT % (repr('Dry'), 0), variables)
    assert calls in ([], [(scenario, input_set, True, None, 'D:\\models\\')])
    assert reloads == (variables['result'] != ['unchanged', 0])
    return variables['result'], len(calls)


def test_what_a_reload_finds(monkeypatch):
    def run(**options):
        return _run_reload(monkeypatch, **options)
    two = {'used': (True, True), 'before': ('rain', 'rain'), 'names': ('snow', 'snow')}
    assert run() == (['reloaded', 0], 1)
    assert run(flags=(True, False), **two) == (['reloaded', 1], 1)
    assert run(flags=(False,)) == (['unchanged', 0], 0)
    assert run(period=(0, 10)) == (['reloaded', 0], 1)
    assert run(period=(2, 9)) == run(period=(1, 8)) == (['period', 0], 1)
    assert run(error=Exception('D:\\secret'), exists=False) == (['missing', 0], 1)
    assert run(error=Exception('D:\\secret')) == (['unreadable', 0], 1)
    assert run(kind='ScenarioCentralDataSource') == (['other', 0], 0)


@pytest.mark.parametrize('flags, answer', [
    ((True, True), ['period', 0]), ((True, False), ['period', 0]), ((False, True), ['unchanged', 0])])
def test_only_series_in_use_need_reloading(monkeypatch, flags, answer):
    # The second series isn't used. Source reloads the file only if one in use is set to reload
    options = {'flags': flags, 'used': (True, False), 'before': ('rain', 'x'), 'names': ('rain', 'y')}
    assert _run_reload(monkeypatch, period=(1, 8), **options)[0] == answer
    if flags[0]:
        assert _run_reload(monkeypatch, **options)[0] == ['reloaded', 0]


def test_the_period_of_a_series_that_is_not_in_use_does_not_matter(monkeypatch):
    options = {'flags': (True, True), 'used': (True, False), 'before': ('rain', 'x'), 'names': ('rain', 'x')}
    assert _run_reload(monkeypatch, period=[(1, 9), (5, 6)], **options) == (['reloaded', 0], 1)


def test_kinds_of_data_source_that_source_never_reloads(monkeypatch):
    assert _run_reload(monkeypatch, kind='GeneratedCentralDataSource', interfaces=('ICentralDataSource',)) == (
        ['unchanged', 0], 0)


@pytest.mark.parametrize('before, name, match, renamed', [
    ('a_b_c_d_e_f', 'a.b,c@d>e\\f', 'ByPosition', 0), ('a.b', ' a_b ', 'ByPosition', 0),
    ('rain', 'snow', 'ByPosition', 1), ('rain', 'snow', 'ByName', 0)])
def test_names_are_compared_as_source_writes_them(monkeypatch, before, name, match, renamed):
    assert _run_reload(monkeypatch, before=(before,), names=(name,), match=match) == (['reloaded', renamed], 1)


def _used_items(chain, items, current):
    """What the script finds, for a chain of input sets from the topmost down and the sets of each item."""
    sets, parent = {}, None
    for name in chain:
        parent = sets[name] = SourceObject(Name=name, ParentInputSet=parent)
    top = sets[chain[0]]
    info = SourceObject('Some.FileCentralDataSource')
    items = [SourceObject(InputSets=[sets[n] for n in names], DataSource=SourceObject(SourceInformation=info, Data=[]))
             for names in items]
    group = SourceObject(Name='rain', InputSetItems=items, DataDetails=[],
                         GetInputSetItem=lambda s: next((i for i in items if top in i.InputSets), None))
    variables = {'scenario': SourceObject(Network=SourceObject(
        InputSets=list(sets.values()), DataManager=SourceObject(DataGroups=[group])))}
    exec(veneer.bundle_scripts.USED_ITEMS_SCRIPT % repr(current), variables)
    return variables['result']


def test_data_that_a_run_ignores_is_found():
    chain = ['Base', 'Mid', 'Low']
    assert _used_items(chain, [['Base']], 'Low') == ['Base', [['rain', 0, [], False]]]
    assert _used_items(chain, [['Low'], ['Base']], 'Low') == ['Base', [['rain', 1, ['Low'], False]]]
    assert _used_items(chain, [['Base', 'Low'], ['Mid']], 'Low') == ['Base', [['rain', 0, ['Mid'], False]]]
    assert _used_items(chain, [['Base'], ['Low']], 'Mid') == ['Base', [['rain', 0, [], False]]]
    assert _used_items(chain, [['Low']], 'Low') == ['Base', [['rain', -1, ['Low'], False]]]


class Configuration(SourceObject):
    """Where an input set's changes come from: text typed in, or a file if it has a Filename."""

    def GetInstructions(self, scenario):
        if isinstance(self.lines, Exception):
            raise self.lines
        return self.lines


MISSING = Exception('Reload on Run is set on a parameter set for this file: C:\\secret\\x.txt, but the file does not exist')


def _start_changes(sets, current, plugins=(), snapshot=False, operations=False, catchments=(), links=(), company='Maker'):
    """
    What the script finds, for input sets given as
    name -> (lines or exception, file?, parent, whether the changes are linked to the parent's)
    """
    objects = {n: SourceObject(Name=n, ParentInputSet=None) for n in sets}
    entries = {}
    for name, (lines, is_file, parent, linked) in sets.items():
        config = Configuration(lines=lines, **({'Filename': 'x.txt', 'ReloadOnRun': True} if is_file else {}))
        objects[name].ParentInputSet = objects.get(parent)
        entries[name] = SourceObject(InputSet=objects[name], Parent=None, Parameters=SourceObject(Configuration=config))
    for name, (_, _, parent, linked) in sets.items():
        entries[name].Parent = entries.get(parent) if linked else None
    manager = SourceObject('RiverSystem.ScenarioExplorer.ParameterSet.ParameterSetManager', interfaces=['IPluginInitialise`1'],
                           ParameterSets=list(entries.values()))
    recorder = SourceObject('RiverSystem.Utils.RecorderPlugin', interfaces=['IPluginAfterStep`1'])
    scenario = SourceObject(
        'RiverSystem.RiverSystemScenario', company=company,
        AllPluginDataModels=[manager, recorder] + list(plugins),
        Network=SourceObject(InputSets=list(objects.values()), Catchments=list(catchments), Links=list(links)),
        OperationsMaster=None if operations is None else SourceObject(OperationsEnabled=operations),
        CurrentConfiguration=SourceObject(SnapshotRunningConfiguration=None if snapshot is None else SourceObject(
            UseSnapshotEnabled=snapshot)))
    variables = {'scenario': scenario}
    exec(veneer.bundle_scripts.START_CHANGES_SCRIPT % repr(current), variables)
    return variables['result']


@pytest.mark.parametrize('lines, is_file, found', [
    ([], False, []), (['', '  ', '// Catchments.A = 1', '\t//x'], False, []), ([], True, []), (['// note'], True, []),
    (['Catchments.A = 1', '// x', 'anything else'], False, [['typed', 'Dry', 2]]),
    (['# not a comment to Source'], False, [['typed', 'Dry', 1]]),
    (['// x\nCatchments.A = 1'], False, [['typed', 'Dry', 1]]),
    (['Catchments.A = 1'], True, [['file', 'Dry', 1]]),
    (MISSING, True, [['missing', 'Dry', 0]]),
    (Exception('Access denied: C:\\secret'), True, [['unreadable', 'Dry', 0]]),
    (Exception('Object reference not set'), False, [['unreadable', 'Dry', 0]])])
def test_changes_in_the_current_input_set_are_found(lines, is_file, found):
    assert _start_changes({'Dry': (lines, is_file, None, False)}, 'Dry') == found


@pytest.mark.parametrize('linked', [True, False])
def test_changes_in_the_sets_it_inherits_from_are_found(linked):
    sets = {'Base': (['a = 1'], False, None, False), 'Mid': ([], False, 'Base', linked),
            'Dry': (['b = 1', 'c = 1'], False, 'Mid', linked), 'Other': (['d = 1'], False, 'Mid', linked)}
    assert _start_changes(sets, 'Dry') == [['typed', 'Dry', 2], ['typed', 'Base', 1]]
    assert _start_changes(sets, 'Mid') == [['typed', 'Base', 1]]


def test_other_changes_at_the_start_of_a_run_are_found():
    sets = {'Dry': ([], False, None, False)}
    assert _start_changes(sets, 'Dry', snapshot=True) == [['snapshot', '', 0]]
    assert _start_changes(sets, 'Dry', operations=True) == [['operations', '', 0]]
    assert _start_changes(sets, 'Dry', snapshot=None, operations=None) == []


def test_any_plugin_model_that_is_not_of_source_itself_is_found():
    sets = {'Dry': ([], False, None, False)}
    # Not only those with a method that a run calls: another could still act, eg on an event
    unknown = [SourceObject('Example.Acts', interfaces=['IPluginRunStart`1']), SourceObject('Example.Other')]
    assert _start_changes(sets, 'Dry', plugins=unknown) == [
        ['plugin', 'Example.Acts', 'Example'], ['plugin', 'Example.Other', 'Example']]
    # The last is a plugin that comes with Source, and the two before it are names from before Source 6
    own = [SourceObject(name, interfaces=['IPluginStep`1']) for name in SOURCE_PLUGIN_MODELS[2:] + [
        'RiverSystem.Metadata.RunLog.RunLogCollector',
        'RiverSystem.Operations.TabularColumnFormatting.OperationsDynamicRecorderSet',
        'RiverSystem.Plugins.ConstituentTotaliser.ConstituentTotaliser']]
    assert _start_changes(sets, 'Dry', plugins=own) == []


def _link(name, models=(), active=None, plugins=(), routing=Routing()):
    return SourceObject('RiverSystem.Link', DisplayName=name, PluginDataModels=list(plugins),
                        GroundWaterModels=list(models), ActiveGroundwaterModel=active, FlowRouting=routing)


def _catchment(name, models=(), units=()):
    return SourceObject('RiverSystem.Catchments.Catchment', DisplayName=name, CatchmentModels=models,
                        FunctionalUnits=[SourceObject(t) for t in ('RiverSystem.Catchments.StandardFunctionalUnit',) + units])


NO_CHANGES = {'Dry': ([], False, None, False)}


def _example_models():
    """A plugin's model, and one of Source's own."""
    return (SourceObject('Example.Plugins.Leak', assembly='Example.Plugins'),
            SourceObject('RiverSystem.Example.Leak', assembly='RiverSystem.Example'))


def test_a_plugins_model_on_a_link_is_told_from_sources_own():
    plugins, own = _example_models()
    links = [_link('Long Reach', plugins=[plugins, own]), _link('Far Reach')]
    assert _start_changes(NO_CHANGES, 'Dry', links=links) == [
        ['plugin on link', 'Long Reach', 'Example.Plugins.Leak'], ['link', 'Long Reach', 'RiverSystem.Example.Leak']]


def test_a_plugins_model_on_a_catchment_is_told_from_sources_own():
    plugins, own = _example_models()
    catchments = [_catchment('Lower Creek', None), _catchment('Upper Creek', [plugins, own])]
    assert _start_changes(NO_CHANGES, 'Dry', catchments=catchments) == [
        ['plugin on catchment', 'Upper Creek', 'Example.Plugins.Leak'],
        ['catchment', 'Upper Creek', 'RiverSystem.Example.Leak']]


def test_a_plugins_own_type_of_link_is_found():
    links = [_link('Long Reach'), _link('Far Reach'), _link('Side Reach')]
    links[0].type_name = 'Example.Plugins.Canal'
    links[1].type_name = 'RiverSystem.Unlisted'
    assert _start_changes(NO_CHANGES, 'Dry', links=links) == [['plugin on link', 'Long Reach', 'Example.Plugins.Canal']]


def test_a_plugins_own_type_of_catchment_or_functional_unit_is_found():
    catchments = [_catchment('Upper Creek'), _catchment('Mid Creek', units=('RiverSystem.Unlisted', 'Example.Plugins.Terrace')),
                  _catchment('Lower Creek')]
    catchments[0].type_name = 'Example.Plugins.Basin'
    assert _start_changes(NO_CHANGES, 'Dry', catchments=catchments) == [
        ['plugin on catchment', 'Upper Creek', 'Example.Plugins.Basin'],
        ['plugin on catchment', 'Mid Creek', 'Example.Plugins.Terrace']]


def test_an_element_with_several_types_from_plugins_is_named_once(stub, tmp_path):
    plugins, _ = _example_models()
    link = _link('Long Reach', plugins=[plugins, plugins])
    link.type_name = 'Example.Plugins.Canal'
    catchment = _catchment('Upper Creek', [plugins], ('Example.Plugins.Terrace',)*2)
    catchment.type_name = 'Example.Plugins.Basin'
    stub.start_changes = _start_changes(NO_CHANGES, 'Dry', catchments=[catchment], links=[link])
    extract(stub, tmp_path)
    found = warnings_of(tmp_path)
    assert sorted(found.pop('plugin_types_on_elements')) == [
        'Example.Plugins.' + name for name in ('Basin', 'Canal', 'Leak', 'Terrace')]
    assert found == {'plugins_on_links': ['Long Reach'], 'plugins_on_catchments': ['Upper Creek']}


def test_a_plugins_groundwater_model_is_told_from_sources_own():
    plugins, own = _example_models()
    links = [_link('Long Reach', [plugins], plugins), _link('Far Reach', [own], own), _link('inactive', [plugins])]
    assert _start_changes(NO_CHANGES, 'Dry', links=links) == [
        ['plugin groundwater', 'Long Reach', 'Example.Plugins.Leak'],
        ['groundwater', 'Far Reach', 'RiverSystem.Example.Leak']]


def _plugin_models_script(**scenario):
    variables = {'scenario': SourceObject('RiverSystem.RiverSystemScenario', **scenario)}
    exec(veneer.bundle_scripts.PLUGIN_MODELS_SCRIPT, variables)
    return variables


@pytest.mark.parametrize('location, company, own', [
    (r'C:\Source\RiverSystem.Extra.dll', 'Maker', True),
    (r'c:\source\RiverSystem.Extra.dll', 'Maker', True),               # as Source itself reports it
    (r'C:\Source\Example.Plugins.dll', 'Someone else', False),        # a plugin put in Source's folder
    (r'C:\Plugins\RiverSystem.Extra.dll', 'Maker', False),            # a plugin with a name like Source's
    ('', 'Maker', False), (r'C:\Source\Extra.dll', '', False), (r'C:\Source\Extra.dll', None, False)])
def test_what_is_sources_own(location, company, own):
    script = _plugin_models_script(location=r'C:\Source\RiverSystem.dll', company='Maker')
    assert script['is_sources_own'](SourceObject('Some.Type', location=location, company=company)) is own


@pytest.mark.parametrize('scenario', [{'company': ''}, {'company': None}, {'location': ''}])
def test_nothing_is_told_apart_if_sources_own_assembly_does_not_say_whose_it_is(scenario):
    script = _plugin_models_script(**scenario)
    for target in (SourceObject('Some.Type', **scenario), SourceObject('Some.Type')):
        with pytest.raises(Exception, match="Couldn't tell which models are Source's own"):
            script['is_sources_own'](target)


def test_the_export_stops_if_it_cannot_tell_which_models_are_sources_own(stub, tmp_path, monkeypatch):
    def failing(script):
        if 'GetInstructions' in script:
            try:
                _start_changes(NO_CHANGES, 'Dry', links=[_link('Long Reach')], company=None)
            except Exception as e:
                raise Exception({'Message': str(e), 'InnerException': None})     # as Veneer passes it on
        return run(script)
    run = stub.model._safe_run
    monkeypatch.setattr(stub.model, '_safe_run', failing)
    with pytest.raises(BundleError, match="Couldn't tell which models are Source's own"):
        extract(stub, tmp_path)


def test_the_plugin_models_of_every_link_and_catchment_are_found():
    plugins, own = _example_models()
    other = SourceObject('Example.Plugins.Dam', assembly='Example.Plugins')
    script = _plugin_models_script(Network=SourceObject(
        Links=[_link('Long Reach', plugins=[own, plugins]), SourceObject(PluginDataModels=None)],
        Catchments=[SourceObject(CatchmentModels=None), SourceObject(CatchmentModels=[other, own])]))
    found = script['element_plugin_models']()
    assert len(found) == 2 and found[0] is plugins and found[1] is other


def test_only_a_groundwater_model_that_a_run_uses_is_found():
    flux, heads = [SourceObject('RiverSystem.GWSWLink.' + n) for n in ('LinkGWFluxModel', 'LinkGWHeadsModel')]
    lag = SourceObject('RiverSystem.Flow.LaggedFlowRoutingWrapper')
    derived = SourceObject('Example.Routing', base_type=Routing().GetType())
    links = [_link('active', [heads, flux], flux), _link('inactive', [flux]), _link('lagged', [flux], flux, routing=lag),
             _link('derived', [flux], flux, routing=derived), _link('without', [flux], flux, routing=None)]
    assert _start_changes({'Dry': ([], False, None, False)}, 'Dry', links=links) == [
        ['groundwater', n, 'RiverSystem.GWSWLink.LinkGWFluxModel'] for n in ('active', 'derived')]


def test_elements_with_the_same_kind_of_model_are_listed_together(stub, tmp_path):
    stub.start_changes = [['catchment', c, 'Example.Model'] for c in ('Upper', 'Lower')] + [
        ['groundwater', 'Reach 1', 'Example.Flux'], ['plugin', 'Example.Plugin', 'Example']]
    with pytest.raises(BundleError, match='catchments Upper, Lower .*Example.Model.*link Reach 1.*Example.Flux'):
        extract(stub, tmp_path)


# --- Refusals with several problems


# What the stub is given, and the message: what comes before the problems, each of them, and what follows
SEVERAL_PROBLEMS = [
    ('other_uses', [['time series', 'other', -1, 'node A; B', 'GaugingFlow', 'rain/rain', True],
                    ['function', 'other', -1, 'catchment A', 'area', '$g', True]],
     "The project can't be exported completely (2 problem(s))",
     ["GaugingFlow of node A; B: time series rain/rain is on something the export doesn't cover",
      "area of catchment A: function $g is on something the export doesn't cover"], ''),
    ('start_changes', [['link', 'Reach 1; lower', 'Example.Model'], ['snapshot', '', 0]],
     "Source would change the model when a run starts, so the exported values might not be the ones a run uses",
     ['the run is set to start from a snapshot (a saved state). Turn that off in Source',
      "link Reach 1; lower has a model (Example.Model, part of Source itself) that can change the link during a run. The export "
      "can't include it. If the model isn't needed, remove it and save the project under a new name"], ''),
    ('unstated', [['losses', 'link 1; upper'], ['unit off', 'A / Crop'], ['losses', 'link 2']],
     "The project has settings that the export can't include, and that change the flow in a run or prevent one",
     ['links with losses or gains that depend on the flow: link 1; upper, link 2',
      'functional units that are switched off, which give no runoff: A / Crop'],
     '. If the model can do without them, change them in Source and save the project under a new name')]


def _refusal(stub, dest, name, value):
    setattr(stub, name, value)
    with pytest.raises(BundleError) as e:
        extract(stub, dest)
    return e.value


@pytest.mark.parametrize('name,value,before,problems,after', SEVERAL_PROBLEMS)
def test_the_message_holds_every_problem(stub, tmp_path, name, value, before, problems, after):
    assert str(_refusal(stub, tmp_path, name, value)) == before + ': ' + '; '.join(problems) + after


@pytest.mark.parametrize('name,value,before,problems,after', SEVERAL_PROBLEMS)
def test_problems_can_be_shown_one_by_one(stub, tmp_path, name, value, before, problems, after):
    error = _refusal(stub, tmp_path, name, value)
    assert error.problems == problems
    assert error.summary == before + after          # with any advice, so that it isn't lost


def test_an_error_with_one_message_has_no_list_of_problems():
    with pytest.raises(BundleError) as e:
        raise BundleError('One; message') from ValueError('cause')
    assert str(e.value) == e.value.summary == 'One; message' and e.value.args == ('One; message',)
    assert e.value.problems == [] and isinstance(e.value.__cause__, ValueError)


class LocalError(BundleError):
    pass


@pytest.mark.parametrize('kind', [BundleError, LocalError])
@pytest.mark.parametrize('options', [{}, {'problems': ['a; b', 'c'], 'advice': 'Do this'}])
def test_an_error_can_be_pickled(kind, options):
    error = kind('Refused', **options)
    again = pickle.loads(pickle.dumps(error))
    assert type(again) is kind and str(again) == str(error)
    assert (again.summary, again.problems) == (error.summary, error.problems)


# --- Settings that no table states


def test_settings_that_no_table_states_stop_the_export(stub, tmp_path):
    stub.unstated = [['link off', 'link 1'], ['link off', 'link 2'], ['analytical', 'link 3']]
    with pytest.raises(BundleError, match="deactivated links.*: link 1, link 2; .*analytical solution.*: link 3. "):
        extract(stub, tmp_path)


# Each kind of setting that the script reports, and what the README says of it
KINDS = {
    'link off': 'a link is deactivated',
    'node off': 'So is a node, if that changes the flow',
    'splits flow': 'a confluence or a gauge also splits flow',
    'analytical': 'uses the analytical solution',
    'piecewise': 'a piecewise table of travel times',
    'losses': 'losses and gains that depend on the flow',
    'rating curve': 'has a rating curve with dead storage',
    'lag storage': 'a link with lag routing holds water at the start of the run',
    'unit off': 'a functional unit is switched off',
    'shared link': 'two catchments are on the same link',
    'aggregated': 'Source aggregates a shorter one',
    'not aggregated': 'no aggregation method is set for it',
    'unclear step': 'can\'t be compared with the run\'s',
}


def test_the_script_the_messages_and_the_readme_cover_the_same_kinds_of_setting():
    script = ast.parse(veneer.bundle_scripts.UNSTATED_SCRIPT % (repr('Dry'), '[]'))
    reported = [call.args[0].elts[0] for call in ast.walk(script)
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == 'append'
                and ast.dump(call.func.value) == ast.dump(ast.parse('result', mode='eval').body)]
    kinds = {ast.literal_eval(kind) for kind in reported}
    assert kinds == set(veneer.bundle.UNSTATED) == set(KINDS)

    # The README has them together, so no line among them may be about something else
    readme = (Path(__file__).parents[1] / 'README.md').read_text(encoding='utf-8').splitlines()
    lines = {kind: [n for n, line in enumerate(readme) if text in line] for kind, text in KINDS.items()}
    assert {kind: len(found) for kind, found in lines.items()} == dict.fromkeys(KINDS, 1)
    found = {n for (n,) in lines.values()}
    assert found == set(range(min(found), max(found) + 1))


@pytest.mark.parametrize('kind', sorted(KINDS))
def test_every_kind_of_setting_has_a_message(stub, tmp_path, kind):
    stub.unstated = [[kind, 'Some name']]
    with pytest.raises(BundleError, match='Some name'):
        extract(stub, tmp_path)


def test_a_series_that_source_would_not_run_with_is_said_to_be_one(stub, tmp_path):
    stub.unstated = [['not aggregated', 'climate / rain']]
    with pytest.raises(BundleError, match="no aggregation method.*Source won't run.*: climate / rain"):
        extract(stub, tmp_path)


class Step(SourceObject):
    def __eq__(self, other):
        return self.seconds == other.seconds

    def GetTimeSpan(self):
        return SourceObject(TotalSeconds=float(self.seconds))


class Series(SourceObject):
    pass


class InputAttribute:
    '''Stands for the attribute that marks an input of a model.'''


def _unstated(monkeypatch, links=(), nodes=(), catchments=(), data=(), uses=(), plugins='[]'):
    """
    What the script finds, in a run with a daily time step.

    data: (name, seconds of its time step, how it is aggregated, the objects it is used on)
    uses: (object, property) for the functions
    plugins: [[type of a plugin's model, whether it has tables], ...], as written in a script
    """
    metadata = types.ModuleType('TIME.Core.Metadata')
    metadata.InputAttribute = InputAttribute
    monkeypatch.setitem(sys.modules, 'TIME.Core', types.ModuleType('TIME.Core'))
    monkeypatch.setitem(sys.modules, metadata.__name__, metadata)
    tools = types.ModuleType('TIME.DataTypes.TimeTools')

    def smaller(a, b):
        if b.seconds is None:
            raise Exception('Cannot decide which is smaller')       # as Source does for irregular steps
        return a if a.seconds <= b.seconds else b
    tools.SmallerTimeStep = smaller
    parent = types.ModuleType('TIME.DataTypes')
    parent.TimeTools = tools
    root = types.ModuleType('TIME')
    root.DataTypes = parent
    for m in (root, parent, tools):
        monkeypatch.setitem(sys.modules, m.__name__, m)

    def usage(target, member):
        return SourceObject(ReflectedItem=SourceObject(TargetObject=target, Member=SourceObject(Name=member)))
    series = [Series(DataInformation=method and SourceObject(AggregationMethod=method),
                     Data=SourceObject(TimeSeries=SourceObject(timeStep=Step(seconds=s)))) for _, s, method, _ in data]
    ignored = Series(DataInformation=SourceObject(AggregationMethod='Sum'),       # for another input set
                     Data=SourceObject(TimeSeries=SourceObject(timeStep=Step(seconds=60))))
    details = [SourceObject(Name=name, Usages=[usage(x, 'rainfall') for x in targets], AssociatedData=[s, ignored])
               for (name, _, _, targets), s in zip(data, series)]
    item = SourceObject(DataSource=SourceObject(Data=series))
    dry = SourceObject(Name='Dry')
    network = SourceObject(
        Links=list(links), Nodes=list(nodes), Catchments=list(catchments), InputSets=[dry],
        DataManager=SourceObject(DataGroups=[
            SourceObject(Name='climate', DataDetails=details, GetInputSetItem=lambda s: item if s is dry else None),
            SourceObject(Name='empty', DataDetails=[], GetInputSetItem=lambda s: None)]),
        FunctionManager=SourceObject(Functions=[SourceObject(Usages=[usage(*u) for u in uses])]))
    variables = {'scenario': SourceObject(
        Network=network, CurrentConfiguration=SourceObject(TimeStep=Step(seconds=86400)))}
    exec(veneer.bundle_scripts.UNSTATED_SCRIPT % (repr('Dry'), plugins), variables)
    return variables['result']


def _settings(name, routing=None, losses=(), curves=(), **values):
    """A link. curves: for each, (dead storage, width) at each of its points."""
    link = dict(DisplayName=name, Deactivated=False, Evaporation=0.0, RainFall=0.0,
                FlowRouting=routing or _storage_routing(), FlowVsLossGainTable=[SourceObject(LossGain=x) for x in losses],
                RatingCurveLibrary=SourceObject(Curves=[
                    SourceObject(Points=[SourceObject(DeadStorage=d, Width=w) for d, w in c]) for c in curves]))
    return SourceObject('RiverSystem.Link', **dict(link, **values))


def _storage_routing(**values):
    return Routing(**dict(dict(UseAnalyticalSolution=False, IsGeneric=True), **values))


def test_ordinary_links_have_nothing_to_report(monkeypatch):
    lag = SourceObject('RiverSystem.Flow.LaggedFlowRoutingWrapper', InitialStorage=0.0, LagTimeInSeconds=86400.0)
    links = [_settings('a'), _settings('b', losses=[0.0, 0.0]), _settings('c', RatingCurveLibrary=None),
             _settings('lag', lag, losses=[1.0], curves=[[(5.0, 1.0)]]), _settings('without', FlowRouting=None),
             _settings('levels only', curves=[[(0.0, 5.0), (0.0, 9.0)], []])]
    assert _unstated(monkeypatch, links) == []


def test_settings_of_links_that_change_flow_are_found(monkeypatch):
    def lag(storage, seconds):
        return SourceObject('RiverSystem.Flow.LaggedFlowRoutingWrapper', InitialStorage=storage, LagTimeInSeconds=seconds)
    derived = SourceObject('Example.Routing', base_type=Routing().GetType(), UseAnalyticalSolution=True, IsGeneric=True)
    links = [_settings('off', Deactivated=True), _settings('exact', _storage_routing(UseAnalyticalSolution=True)),
             _settings('derived', derived), _settings('table', _storage_routing(IsGeneric=False)),
             _settings('leaky', losses=[0.0, -1.0]), _settings('dead', curves=[[(0.0, 0.0)], [(0.0, 5.0), (7.0, 9.0)]]),
             _settings('filled', lag(5.0, 86400.0)), _settings('rounded to a day', lag(5.0, 43200.0)),
             _settings('rounded to 0', lag(5.0, 43199.0))]
    assert _unstated(monkeypatch, links) == [
        ['link off', 'off'], ['analytical', 'exact'], ['analytical', 'derived'], ['piecewise', 'table'],
        ['losses', 'leaky'], ['rating curve', 'dead'], ['lag storage', 'filled'],
        ['lag storage', 'rounded to a day']]


@pytest.mark.parametrize('prop', ['Evaporation', 'RainFall'])
def test_a_rating_curve_matters_if_there_is_rain_or_evaporation(monkeypatch, prop):
    curve = [[(0.0, 5.0)]]
    links = [_settings('value', curves=curve, **{prop: 2.0}), _settings('fed', curves=curve), _settings('other', curves=curve),
             _settings('no curve', **{prop: 2.0}), _settings('no width', curves=[[(0.0, 0.0)]], **{prop: 2.0})]
    uses = [(links[1], prop), (links[2], 'TimeSeriesFlux')]
    assert _unstated(monkeypatch, links, uses=uses) == [['rating curve', 'value'], ['rating curve', 'fed']]


def _node(name, model=NodeModel(), up=1, down=1, partition=None, off=True):
    return SourceObject(Name=name, NodeModel=model, FlowPartitioning=partition, Deactivated=off,
                        UpstreamLinks=[SourceObject()] * up, DownstreamLinks=[SourceObject()] * down)


def test_nodes_that_split_flow_but_look_like_another_type_are_found(monkeypatch):
    # The network gives a node's type as its model's, and leaves out how it splits flow
    splitter = SourceObject('Some.Partitioner')
    nodes = [_node('confluence', partition=splitter, off=False), _node('gauge', Gauge(), partition=splitter, off=False),
             _node('two ways', down=2, off=False), _node('one way', up=3, off=False), _node('outlet', down=0, off=False),
             _node('splitter', None, down=2, partition=splitter, off=False),
             _node('storage', SourceObject('Some.StorageNodeModel'), down=2, partition=splitter, off=False)]
    assert _unstated(monkeypatch, nodes=nodes) == [
        ['splits flow', n] for n in ('confluence', 'gauge', 'two ways')]


def test_deactivated_nodes_that_change_flow_are_found(monkeypatch):
    storage = SourceObject('Some.StorageNodeModel')
    nodes = [_node('in line'), _node('gauge', Gauge()), _node('plain', None), _node('top', up=0), _node('end', down=0),
             _node('junction', up=2), _node('split', down=2), _node('storage', storage), _node('splitter', None, partition=storage),
             _node('on', storage, up=2, down=2, off=False)]
    assert _unstated(monkeypatch, nodes=nodes) == [
        ['node off', n] for n in ('junction', 'split', 'storage', 'splitter')]


def test_units_and_catchments_that_a_run_leaves_out_are_found(monkeypatch):
    def unit(name, active, area):
        return SourceObject(IsActive=active, areaInSquareMeters=area, definition=SourceObject(Name=name),
                            rainfallRunoffModel=None)
    first, second = SourceObject(DisplayName='link 1'), SourceObject(DisplayName='link 2')
    catchments = [
        SourceObject(DisplayName='A', DownstreamLink=first, FunctionalUnits=[unit('Forest', False, 5.0), unit('Crop', True, 5.0)]),
        SourceObject(DisplayName='B', DownstreamLink=second, FunctionalUnits=[unit('Forest', False, 0.0)]),
        SourceObject(DisplayName='C', DownstreamLink=first, FunctionalUnits=[]),
        SourceObject(DisplayName='D', DownstreamLink=None, FunctionalUnits=[]),
        SourceObject(DisplayName='E', DownstreamLink=None, FunctionalUnits=[])]
    assert _unstated(monkeypatch, catchments=catchments) == [['unit off', 'A / Forest'], ['shared link', 'C (link 1)']]


def test_shorter_series_that_reach_the_tables_are_found(monkeypatch):
    runoff, link = Runoff(), _settings('link 1')
    unit = SourceObject(IsActive=True, areaInSquareMeters=5.0, definition=SourceObject(Name='Forest'),
                        rainfallRunoffModel=runoff)
    catchment = SourceObject(DisplayName='A', DownstreamLink=None, FunctionalUnits=[unit])
    gauge, replaced = Gauge(), SourceObject('Some.RunoffModel')
    data = [('hourly', 3600, 'Sum', [runoff]), ('on a link', 3600, 'Sum', [link]),
            ('on routing', 3600, 'Sum', [link.FlowRouting]), ('on both', 3600, 'Sum', [gauge, runoff]),
            ('no method', 3600, 'NotSet', [runoff]), ('unknown', 3600, None, [runoff]),
            # A run's time step or longer
            ('daily', 86400, 'Sum', [runoff]), ('daily, no method', 86400, 'NotSet', [runoff]),
            ('monthly', 2592000, 'Sum', [runoff]),
            # These don't reach the tables
            ('unused', 3600, 'Sum', []), ('observed', 3600, 'Sum', [gauge]), ('left over', 3600, 'Sum', [replaced]),
            ('observed, no method', 3600, 'NotSet', [gauge]), ('left over, no method', 3600, 'NotSet', [replaced])]
    assert _unstated(monkeypatch, links=[link], catchments=[catchment], data=data) == [
        ['aggregated', 'climate / hourly'], ['aggregated', 'climate / on a link'],
        ['aggregated', 'climate / on routing'], ['aggregated', 'climate / on both'],
        ['not aggregated', 'climate / no method'], ['not aggregated', 'climate / unknown']]


def test_only_a_series_that_reaches_the_tables_needs_a_step_that_can_be_compared(monkeypatch):
    link = _settings('link 1')
    data = [('unused', None, 'Sum', []), ('observed', None, 'Sum', [Gauge()]), ('irregular', None, 'Sum', [link]),
            ('hourly', 3600, 'Sum', [link])]
    assert _unstated(monkeypatch, links=[link], data=data) == [
        ['unclear step', 'climate / irregular'], ['aggregated', 'climate / hourly']]


class PluginModel(SourceObject):
    '''A model of which one property is an input. The script's stand-ins put every series on rainfall.'''
    input = None

    def GetType(self):
        def members(name):
            return [SourceObject(IsDefined=lambda kind, inherit: kind is InputAttribute and name == self.input)]
        return SourceObject(FullName=self.type_name, BaseType=None, GetMember=members)


@pytest.mark.parametrize('seconds, problem', [(3600, 'aggregated'), (None, 'unclear step')])
def test_a_shorter_series_on_a_plugins_model_matters_only_if_it_is_exported(monkeypatch, seconds, problem):
    listed, unlisted = PluginModel('Example.Wet', input='rainfall'), PluginModel('Example.Wet', input='P')
    unnamed, own = PluginModel('Example.Outer+Wet', input='rainfall'), PluginModel('Some.RunoffModel', input='P')
    units = [SourceObject(IsActive=True, areaInSquareMeters=5.0, rainfallRunoffModel=m) for m in (listed, unlisted, unnamed, own)]
    catchment = SourceObject(DisplayName='A', DownstreamLink=None, FunctionalUnits=units)
    link = _settings('link 1', PluginModel('Example.Slow', input='P', InitialStorage=0))
    data = [(name, seconds, 'Sum', targets) for name, targets in (
        ('listed', [listed]), ('unlisted', [unlisted]), ('unnamed', [unnamed]), ('own', [own]), ('routing', [link.FlowRouting]),
        ('both', [unlisted, own]), ('link', [link]))]
    plugins = "[['Example.Wet', True], ['Example.Outer+Wet', False], ['Example.Slow', True]]"
    assert _unstated(monkeypatch, links=[link], catchments=[catchment], data=data, plugins=plugins) == [
        [problem, 'climate / ' + name] for name in ('listed', 'own', 'both', 'link')]


def test_the_script_is_told_which_plugins_models_have_tables(stub, tmp_path):
    _use_plugin(stub, 'Example.Outer+Wet')
    stub.model_facts['types'] += [['Example.Wet', False], ['M', True]]
    extract(stub, tmp_path)
    script, = [s for s in stub.model.scripts if 'UseAnalyticalSolution' in s]
    line, = [l for l in script.splitlines() if l.startswith('plugins = ')]
    assert ast.literal_eval(line[10:]) == [['Example.Outer+Wet', False], ['Example.Wet', True]]


# --- Analysis type


def test_the_analysis_type_is_recorded(stub, tmp_path, caplog):
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    assert json.loads((tmp_path/'run_config.json').read_text())['analysis_type'] == stub.analysis[0]
    assert not caplog.records


def test_any_other_analysis_type_is_exported_with_a_warning(stub, tmp_path, caplog):
    stub.analysis = ('RiverSystem.Other.WarmupConfiguration', 'Run with warm up')
    with caplog.at_level('WARNING', logger='veneer.bundle'):
        extract(stub, tmp_path)
    message, = [r.getMessage() for r in caplog.records]
    assert 'Run with warm up' in message and 'single' in message
    assert warnings_of(tmp_path) == {'not_a_single_run': ['Run with warm up']}
    assert json.loads((tmp_path/'run_config.json').read_text())['analysis_type'] == stub.analysis[0]


def test_results_need_a_single_run(stub, tmp_path):
    stub.analysis = ('RiverSystem.Other.WarmupConfiguration', 'Run with warm up')
    with pytest.raises(BundleError, match='Run with warm up'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    assert stub.events == [] and not list(tmp_path.iterdir())


# --- The zip


@pytest.fixture
def temp_folders(tmp_path_factory, monkeypatch):
    """The folder in which temporary folders are made."""
    folder = tmp_path_factory.mktemp('temporary')
    monkeypatch.setattr(tempfile, 'tempdir', str(folder))
    return folder


def test_bundle_lists_its_files(stub, tmp_path):
    out = write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert out == tmp_path/'m.zip'
    with zipfile.ZipFile(out) as z:
        man = json.loads(z.read('manifest.json'))
        assert man['schema_version'] == '2.1.0' and man['source_version'] == stub.source_version
        assert man['files'] == sorted(set(z.namelist()) - {'manifest.json'})


def test_manifest(stub, tmp_path):
    with zipfile.ZipFile(write_bundle(stub, tmp_path/'m.zip', 'Mini')) as z:
        man = json.loads(z.read('manifest.json'))
        digest = hashlib.sha256()
        for name in man['files']:
            digest.update(name.encode() + b'\0')
        for name in man['files']:
            digest.update(z.read(name))
    assert set(man) == {'schema_version', 'model_name', 'source_version', 'veneer_version',
                        'extractor_version', 'exported_at', 'sha256', 'files'}
    assert man['schema_version'] == veneer.bundle.BUNDLE_SCHEMA_VERSION == '2.1.0'
    assert man['model_name'] == 'Mini' and man['veneer_version'] == '20261104'
    assert man['extractor_version'] == 'veneer-py ' + veneer.__version__
    assert datetime.fromisoformat(man['exported_at']).utcoffset().total_seconds() == 0
    assert man['sha256'] == digest.hexdigest()


def test_an_unchanged_project_gives_the_same_files(stub, tmp_path, monkeypatch):
    find_inputs, find_parameters = StubModel.find_inputs, StubModel.find_parameters
    now = time.time()
    digests, columns = [], []
    for step in (1, -1):
        # veneer-py gives the names in an order that varies from run to run
        monkeypatch.setattr(StubModel, 'find_inputs', lambda self, m: sorted(find_inputs(self, m))[::step])
        monkeypatch.setattr(StubModel, 'find_parameters', lambda self, m: sorted(find_parameters(self, m))[::step])
        monkeypatch.setattr(time, 'time', lambda: now + 100*step)
        with zipfile.ZipFile(write_bundle(stub, tmp_path/'m.zip', 'Mini')) as z:
            digests.append(json.loads(z.read('manifest.json'))['sha256'])
            columns.append({n: gzip.decompress(z.read(n)).splitlines()[0] for n in z.namelist() if n.endswith('.gz')})
    assert columns[0] == columns[1]
    assert digests[0] == digests[1]


def test_no_zip_is_left_after_a_failure(stub, tmp_path):
    stub.fail('tabulate_inputs')
    with pytest.raises(BundleError):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(tmp_path.glob('*.zip*'))


def _old_zip(path):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('old', 'old')


def _project(path, *scenarios):
    '''A project file, as far as veneer-py reads one.'''
    names = ''.join('<ScenarioMetadata><Name>%s</Name></ScenarioMetadata>' % n for n in scenarios)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('project.fdb', '')
        z.writestr('ProjectMetadata.xml', '<ProjectMetadata><Scenarios>%s</Scenarios></ProjectMetadata>' % names)


def test_an_existing_zip_is_replaced(stub, tmp_path):
    _old_zip(tmp_path/'m.zip')
    assert 'manifest.json' in zipfile.ZipFile(write_bundle(stub, tmp_path/'m.zip', 'Mini')).namelist()


@pytest.mark.parametrize('make', [
    _project, lambda path: path.write_text('text'), lambda path: path.write_text(''), lambda path: path.mkdir()])
def test_anything_else_that_exists_is_not_replaced(stub, tmp_path, make):
    out = tmp_path/'m.zip'; make(out)
    before = None if out.is_dir() else out.read_bytes()
    with pytest.raises(BundleError, match="m.zip exists and isn't a zip file"):
        write_bundle(stub, out, 'Mini')
    assert out.is_dir() if before is None else out.read_bytes() == before
    assert stub.series_requests == [] and [p.name for p in tmp_path.iterdir()] == ['m.zip']


@pytest.mark.parametrize('name', ['Old.rsproj', 'OLD.RSPROJ'])
def test_no_existing_project_is_replaced_whatever_it_holds(stub, tmp_path, name):
    _old_zip(tmp_path/name); before = (tmp_path/name).read_bytes()
    with pytest.raises(BundleError, match='is a Source project'):
        write_bundle(stub, tmp_path/name, 'Mini')
    assert (tmp_path/name).read_bytes() == before


def _other_paths(folder, monkeypatch):
    '''Other ways to write the path of Mini.rsproj in this folder.'''
    monkeypatch.chdir(folder)
    os.link(folder/'Mini.rsproj', folder/'link.zip')
    (folder/'below').mkdir()
    paths = ['Mini.rsproj', folder/'below'/'..'/'Mini.rsproj', folder/'link.zip']
    return paths + [str(folder/'MINI.RSPROJ')] if sys.platform == 'win32' else paths


def test_the_project_is_never_replaced(stub, tmp_path, monkeypatch):
    project = tmp_path/'Mini.rsproj'
    _project(project); before = project.read_bytes()
    stub.project = str(project)
    for out in [project] + _other_paths(tmp_path, monkeypatch):
        with pytest.raises(BundleError, match='is the project being exported'):
            write_bundle(stub, out, 'Mini')
    assert project.read_bytes() == before and stub.series_requests == []


def test_a_project_that_is_not_on_the_disk_is_not_written_to(stub, tmp_path):
    stub.project = str(tmp_path/'Mini.rsproj')
    with pytest.raises(BundleError, match='is the project being exported'):
        write_bundle(stub, tmp_path/'below'/'..'/'Mini.rsproj', 'Mini')


def test_another_file_named_part_is_left_alone(stub, tmp_path):
    (tmp_path/'m.zip.part').write_text('mine')
    write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert (tmp_path/'m.zip.part').read_text() == 'mine' and len(list(tmp_path.iterdir())) == 2


def test_two_exports_to_one_place_do_not_share_a_file(stub, tmp_path, monkeypatch):
    parts = []
    replace = os.replace
    monkeypatch.setattr(os, 'replace', lambda part, out: parts.append(Path(part)) or replace(part, out))
    for _ in range(2):
        write_bundle(stub, tmp_path/'Example.zip', 'Mini')
    assert parts[0] != parts[1] and all(p.parent == tmp_path and p.suffix == '.part' for p in parts)
    assert all(len(p.name) == len('Example.zip.part') for p in parts)


@pytest.mark.parametrize('method', ['write_json', 'write_csv', 'writeable'])
def test_a_full_drive_for_temporary_files_is_reported(stub, tmp_path, temp_folders, monkeypatch, method):
    def full(*args):
        raise OSError(errno.ENOSPC, 'No space left on device', 'C:\\Users\\someone\\x.json')
    monkeypatch.setattr(BundleExtractor, method, full)
    with pytest.raises(BundleError, match="isn't enough free space for the export's temporary files") as e:
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    # A cause would say that the zip can't be written
    assert 'someone' not in str(e.value) and e.value.__cause__ is None
    assert not list(tmp_path.iterdir()) and not list(temp_folders.iterdir())


def test_a_failure_to_write_a_json_file_is_not_lost(stub, tmp_path, temp_folders, monkeypatch):
    class Full(io.StringIO):
        def close(self):
            if not self.closed:
                super().close()
                raise OSError(errno.ENOSPC, 'No space left on device')
    monkeypatch.setattr(BundleExtractor, 'writeable', lambda self, name: Full())
    with pytest.raises(BundleError, match="isn't enough free space"):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')


# --- Warnings in the bundle


def _warnings_in(out):
    with zipfile.ZipFile(out) as z:
        return json.loads(z.read('run_config.json'))['warnings']


def test_warnings_are_always_in_the_bundle(stub, tmp_path):
    assert _warnings_in(write_bundle(stub, tmp_path/'m.zip', 'Mini')) == []
    stub.gauges = [[2, 'Weir', 'False']]
    stub.other_uses = [_gauge_use(2, 'Weir'), _gauge_use(2, 'Weir', used='flows/other')]
    warning, = _warnings_in(write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True))
    assert warning == {'code': 'gauge_observations', 'message': veneer.bundle.WARNINGS['gauge_observations'],
                       'items': ['Weir']}


def test_every_warning_is_described():
    readme = (Path(__file__).parents[1] / 'README.md').read_text(encoding='utf-8')
    for code, message in veneer.bundle.WARNINGS.items():
        assert re.fullmatch('[a-z]+(_[a-z]+)*', code) and message.endswith('.') and '`%s`' % code in readme
        # With what is added if there are too many names
        assert len(message) < veneer.bundle.MAX_WARNING_TEXT - 100
    assert len(veneer.bundle.WARNINGS) <= 100             # each is there at most once


def _warnings_by_code(folder):
    return {w['code']: w for w in json.loads((folder/'run_config.json').read_text())['warnings']}


def test_a_list_that_is_too_long_is_left_empty(stub, tmp_path):
    stub.start_changes = [['plugin on link', 'Reach %d' % i, 'Example.Plugins.Leak'] for i in range(10001)]
    extract(stub, tmp_path)
    found = _warnings_by_code(tmp_path)
    assert found['plugins_on_links']['items'] == []
    assert found['plugins_on_links']['message'].endswith('There are 10001 of them, too many to list.')
    assert found['plugins_on_links']['message'].startswith(veneer.bundle.WARNINGS['plugins_on_links'])
    assert found['plugin_types_on_elements']['items'] == ['Example.Plugins.Leak']


def test_a_list_as_long_as_the_limit_is_kept(stub, tmp_path):
    stub.start_changes = [['plugin on link', 'Reach %d' % (i % 10000), 'Example.Plugins.Leak'] for i in range(10001)]
    extract(stub, tmp_path)
    assert len(warnings_of(tmp_path)['plugins_on_links']) == 10000


def test_names_and_sentences_keep_to_the_limit(stub, tmp_path):
    stub.start_changes = [['plugin on link', 'R' * 1500, 'Example.Plugins.Leak']]
    extract(stub, tmp_path)
    assert warnings_of(tmp_path)['plugins_on_links'] == ['R' * 997 + '...']


def test_a_name_of_the_limit_is_kept_and_counted_names_keep_to_it(stub, tmp_path):
    stub.start_changes = [['plugin on link', name, 'Example.Plugins.Leak']
                          for name in ('R' * 1000, 'S' * 1000 + 'a', 'S' * 1000 + 'b')]
    extract(stub, tmp_path)
    kept, counted = warnings_of(tmp_path)['plugins_on_links']
    assert kept == 'R' * 1000
    assert len(counted) == 1000 and counted.endswith('... (2 of this name)')


def test_private_text_beyond_the_limit_of_a_name_is_found_too(stub, tmp_path):
    stub.start_changes = [['plugin on link', 'R' * 990 + ' D:\\data\\x', 'Example.Plugins.Leak']]
    out = write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert _warnings_in(out)[0]['items'] == ['x']


def _five_long_lists(stub, sizes, character='x'):
    '''Give the export five codes, each with 10,000 names of the sizes given.'''
    def names(size):
        return ['%05d' % i + character * (size - 5) for i in range(10000)]
    links, catchments, leftovers, plugins, constituents = map(names, sizes)
    stub.start_changes = [['plugin on link', n, 'Example.Plugins.Leak'] for n in links]
    stub.start_changes += [['plugin on catchment', n, 'Example.Plugins.Leak'] for n in catchments]
    stub.other_uses = [['function', kind, -1, 'an object', 'k', n, True] for kind, found in (
        ('replaced', leftovers), ('plugin', plugins), ('constituent', constituents)) for n in found]
    return ['plugins_on_links', 'plugins_on_catchments', 'leftovers', 'plugin_inputs', 'constituent_attachments']


@pytest.mark.parametrize('sizes, character, emptied', [
    ([200] * 5, 'x', 4), ([190, 190, 60, 200, 60], 'x', 2),
    ([100] * 5, '\u00e9', 5)])                          # which takes 6 bytes in the file
def test_all_lists_together_keep_to_the_files_limit(stub, tmp_path, sizes, character, emptied):
    codes = _five_long_lists(stub, sizes, character)
    extract(stub, tmp_path)
    assert (tmp_path/'run_config.json').stat().st_size <= 4000000
    found = _warnings_by_code(tmp_path)
    assert set(found) == set(codes) | {'plugin_types_on_elements'}
    empty = [code for code in codes if not found[code]['items']]
    assert len(empty) == emptied
    for code in codes:
        message = veneer.bundle.WARNINGS[code]
        if code in empty:
            message += ' There are 10000 of them, too many to list.'
        assert found[code]['message'] == message and len(found[code]['items']) in (0, 10000)
    # The longest is emptied first
    size = dict(zip(codes, sizes))
    assert min(size[c] for c in empty) >= max([size[c] for c in codes if c not in empty] or [0])


@pytest.mark.parametrize('name, item', [
    ('C:\\Users\\STUB_USER\\rain.csv', 'rain.csv'), ('D:/data/rain.csv', 'rain.csv'), ('files/rain', 'files/rain'),
    ('C_Users_STUB_USER_rain_csv', '(a name with a file path in it)')])
def test_warnings_hold_no_private_text(stub, tmp_path, name, item):
    stub.other_uses = [_leftover('old model', 'pet', name)]
    warning, = _warnings_in(write_bundle(stub, tmp_path/'m.zip', 'Mini'))
    assert warning['code'] == 'leftovers' and warning['items'] == [item]


def test_names_that_become_one_are_counted(stub, tmp_path):
    names = ['C:\\Users\\STUB_USER\\a\\Flow', 'C:\\Users\\STUB_USER\\b\\Flow', 'Flow', 'Rain']
    names += ['C_Users_STUB_USER_%s_csv' % n for n in 'xy']
    stub.other_uses = [_leftover('old model', 'pet', n) for n in names + names]
    warning, = _warnings_in(write_bundle(stub, tmp_path/'m.zip', 'Mini'))
    assert warning['items'] == ['Flow (3 of this name)', 'Rain', '(a name with a file path in it) (2 of this name)']


def _use_unnameable_types(stub, *names):
    '''Give each unit but the first a plugin's runoff model of one of these types.'''
    stub.runoff[1:] = [Row(('B', 'Unit %d' % i), name) for i, name in enumerate(names)]
    for name in names:
        stub.model.types[name] = {'inputs': [], 'parameters': []}
        stub.model_facts['types'].append([name, False])


def test_types_without_settings_are_the_last_to_be_left_out_of_the_lists(stub, tmp_path, monkeypatch):
    names = ['Example.Plugins.Wet<%s>' % (c * 900) for c in 'ABC']
    _use_unnameable_types(stub, *names)
    stub.start_changes = [['plugin on link', 'Long Reach %080d' % i, 'Example.Plugins.Leak'] for i in range(20)]
    monkeypatch.setattr(veneer.bundle, 'MAX_RUN_CONFIG_BYTES', 4200)
    extract(stub, tmp_path)
    found = _warnings_by_code(tmp_path)
    assert found['settings_not_exported']['items'] == names            # though it is the longest
    assert found['plugins_on_links']['items'] == []
    assert (tmp_path/'run_config.json').stat().st_size <= 4200


@pytest.mark.parametrize('limit, value', [
    ('MAX_RUN_CONFIG_BYTES', 2000), ('MAX_WARNING_NAMES', 2), ('MAX_WARNING_TEXT', 900)])
def test_types_without_settings_that_cannot_all_be_named_stop_the_export(stub, tmp_path, monkeypatch, limit, value):
    _use_unnameable_types(stub, *['Example.Plugins.Wet<%s>' % (c * 900) for c in 'ABC'])
    extract(stub, tmp_path/'within')
    monkeypatch.setattr(veneer.bundle, limit, value)
    with pytest.raises(BundleError, match='types of plugin model.* must be listed in full'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not (tmp_path/'m.zip').exists()


# --- What messages leave out


FAULT = {'Message': 'Exception has been thrown', 'StackTrace': '   at Some.Method() in D:\\build\\Some.cs:line 3',
         'InnerException': {'Message': "Could not find file 'C:\\Users\\some one\\My data\\rain.csv'.",
                            'StackTrace': '   at Other.Method()'}}


@pytest.mark.parametrize('error, says', [
    (Exception(FAULT), "Exception has been thrown: Could not find file 'rain.csv'."),
    (VeneerHTTPError(500, 'http://localhost:9876/network', json.dumps(FAULT)),
     "Exception has been thrown: Could not find file 'rain.csv'."),
    (VeneerHTTPError(500, 'http://localhost:9876/runs', json.dumps(
        {'Message': 'The run failed', 'StackTrace': None, 'Log': ['Starting', 'No file D:\\data\\inflow.csv']})),
     'The run failed (Starting; No file inflow.csv)'),
    (Exception({'Message': None, 'ExceptionType': 'Some.Fault', 'StackTrace': '   at C:\\build'}), 'Some.Fault'),
    (Exception('It failed\n   at Some.Method()\n   at Other.Method()'), 'It failed'),
    (OSError(2, 'No such file', 'C:\\Users\\some one\\rain.csv'), "[Errno 2] No such file: 'rain.csv'"),
    (Exception('Can\'t open \\\\server\\share\\data\\rain.csv'), "Can't open rain.csv"),
    (Exception('Could not find file C:\\models\\rain.csv. Units are m3/day not ML/day'),
     'Could not find file rain.csv. Units are m3/day not ML/day'),
    (Exception('Could not read C:/some one/rain.csv as m3/day or ML/day'), 'Could not read rain.csv as m3/day or ML/day'),
    (Exception("No part of 'C:/Dr. Some One/data'. Units are m3/day"), "No part of 'data'. Units are m3/day"),
    (Exception("No part of 'C:\\Users\\O'Someone\\data' or 'D:\\x\\y'"), "No part of 'data' or 'y'"),
    (Exception('Not C:\\some.one files\\Dr. X\\a.csv to \\\\server\\share\\b.csv'), 'Not a.csv to b.csv'),
    (Exception('Not D:/some.one files/rain.csv or D:\\build/some one/a.csv'), 'Not rain.csv or a.csv'),
    (Exception('Ratio A:/B is wrong'), 'Ratio A:/B is wrong'),
    (Exception('No reply from http://localhost:9876/network'), 'No reply from http://localhost:9876/network')])
def test_messages_have_no_stack_trace_or_folder(stub, tmp_path, monkeypatch, caplog, error, says):
    def fail(url):
        raise error
    monkeypatch.setattr(stub, 'retrieve_json', fail)
    with caplog.at_level('DEBUG', logger='veneer.bundle'), pytest.raises(BundleError) as e:
        extract(stub, tmp_path)
    assert str(e.value) == 'network failed: ' + says and e.value.__cause__ is error
    assert any(r.levelname == 'DEBUG' and r.exc_info and r.exc_info[1] is error for r in caplog.records)


def test_a_zip_that_cannot_be_written_is_named_without_its_folder(stub, tmp_path):
    with pytest.raises(BundleError, match='Could not write m.zip: ') as e:
        write_bundle(stub, tmp_path/'nowhere'/'m.zip', 'Mini')
    assert 'nowhere' not in str(e.value)


def test_an_existing_zip_survives_a_failed_export(stub, tmp_path):
    _old_zip(tmp_path/'m.zip'); stub.fail('tabulate_inputs')
    with pytest.raises(BundleError):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert zipfile.ZipFile(tmp_path/'m.zip').namelist() == ['old']


def test_a_failure_while_zipping_leaves_nothing(stub, tmp_path, monkeypatch):
    def disk_full(*args, **kwargs):
        raise OSError('disk full')
    _old_zip(tmp_path/'m.zip')
    monkeypatch.setattr(zipfile.ZipFile, 'write', disk_full)
    with pytest.raises(BundleError, match='disk full'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert [p.name for p in tmp_path.iterdir()] == ['m.zip']
    assert zipfile.ZipFile(tmp_path/'m.zip').namelist() == ['old']


@pytest.fixture
def held(monkeypatch):
    """Files that can't be deleted, by name, with how many more attempts to delete each will fail."""
    names = {}
    unlink = os.unlink

    def refuse_held(path, *args, **kwargs):
        name = '.part' if str(path).endswith('.part') else os.path.basename(path)
        if names.get(name, 0) > 0:
            names[name] -= 1
            raise PermissionError(13, 'in use', str(path))
        unlink(path, *args, **kwargs)
    monkeypatch.setattr(os, 'unlink', refuse_held)
    monkeypatch.setattr(time, 'sleep', lambda seconds: None)
    return names


def _files(folder):
    return [p.name for p in folder.rglob('*') if p.is_file()]


def _is_warned_of(caplog, *paths):
    message, = [r.getMessage() for r in caplog.records if r.name == 'veneer.bundle' and r.levelname == 'WARNING']
    return 'Could not delete' in message and '\n' not in message and all(str(p) in message for p in paths)


def test_nothing_is_left_after_an_export(stub, tmp_path, temp_folders, caplog):
    write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert _files(tmp_path) == ['m.zip'] and not list(temp_folders.iterdir())
    assert not caplog.records


def test_a_finished_zip_is_returned_if_a_temporary_file_is_held(stub, tmp_path, temp_folders, held, caplog):
    held['network.json'] = 1000
    assert write_bundle(stub, tmp_path/'m.zip', 'Mini') == tmp_path/'m.zip'
    assert zipfile.ZipFile(tmp_path/'m.zip').testzip() is None
    assert _files(temp_folders) == ['network.json']          # everything else is deleted
    assert _is_warned_of(caplog, *temp_folders.iterdir())


@pytest.mark.parametrize('failure', [BundleError('private text'), ValueError('unexpected'), KeyboardInterrupt()])
def test_a_failure_is_reported_as_it_is_if_a_temporary_file_is_held(
        stub, tmp_path, temp_folders, held, caplog, monkeypatch, failure):
    def fail(*args):
        raise failure
    monkeypatch.setattr(veneer.bundle, '_checked_contents', fail)
    held['network.json'] = 1000
    with pytest.raises(type(failure)) as e:
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert e.value is failure
    assert _files(tmp_path) == [] and _files(temp_folders) == ['network.json']
    assert _is_warned_of(caplog, *temp_folders.iterdir())


def test_why_a_zip_was_not_written_is_reported_if_the_part_is_held(
        stub, tmp_path, temp_folders, held, caplog, monkeypatch):
    def disk_full(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(zipfile.ZipFile, 'write', disk_full)
    held.update({'.part': 1000, 'network.json': 1000})
    with pytest.raises(BundleError, match='disk full'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert _files(temp_folders) == ['network.json']
    part, = tmp_path.iterdir()
    assert _is_warned_of(caplog, part, *temp_folders.iterdir())


def test_a_file_held_for_a_moment_is_deleted(stub, tmp_path, temp_folders, held, caplog):
    held['network.json'] = 1
    write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(temp_folders.iterdir()) and not caplog.records


@pytest.mark.skipif(sys.platform != 'win32', reason='only Windows keeps an open file from being deleted')
def test_a_finished_zip_is_returned_if_a_temporary_file_is_open(stub, tmp_path, temp_folders, caplog, monkeypatch):
    opened = []
    replace = os.replace

    def open_one(*args):
        opened.append(open(next(temp_folders.rglob('network.json'))))
        replace(*args)
    monkeypatch.setattr(os, 'replace', open_one)
    try:
        assert write_bundle(stub, tmp_path/'m.zip', 'Mini') == tmp_path/'m.zip'
        assert _files(temp_folders) == ['network.json']
    finally:
        for f in opened:
            f.close()
    assert _is_warned_of(caplog, *temp_folders.iterdir())


def test_the_temporary_folder_is_removed(stub, tmp_path, temp_folders):
    write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(temp_folders.iterdir())
    stub.events.clear(); stub.fail('tabulate_inputs')
    with pytest.raises(BundleError):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(temp_folders.iterdir())


def test_each_export_starts_from_an_empty_folder(stub, tmp_path):
    write_bundle(stub, tmp_path/'m.zip', 'Mini')
    for row in stub.runoff:
        row.model, row.series, row.functions = 'Bare', {}, {}
    with zipfile.ZipFile(write_bundle(stub, tmp_path/'m.zip', 'Mini')) as z:
        assert 'rr-Bare.csv.gz' in z.namelist() and 'rr-M.csv.gz' not in z.namelist()


# --- Results


def test_results_are_optional(stub, tmp_path):
    names = zipfile.ZipFile(write_bundle(stub, tmp_path/'a.zip', 'M', with_results=True)).namelist()
    assert 'results/downstream_flow_volume.csv.gz' in names and 'results/units.json' in names
    stub.events.clear()
    assert not any(n.startswith('results/') for n in
                   zipfile.ZipFile(write_bundle(stub, tmp_path/'b.zip', 'M')).namelist())


def test_results_hold_links_only(stub, tmp_path):     # stub also returns a node series
    with zipfile.ZipFile(write_bundle(stub, tmp_path/'a.zip', 'M', with_results=True)) as z:
        df = pd.read_csv(io.BytesIO(z.read('results/downstream_flow_volume.csv.gz')), compression='gzip', index_col=0)
        assert json.loads(z.read('results/units.json')) == {'downstream_flow_volume': 'm3/day'}
    assert list(df.columns) == stub.link_names
    assert df['link 1'].to_dict() == {'2007-01-01': 10.0, '2007-01-02': 20.0, '2007-01-03': 30.0}


def test_link_missing_from_results_or_sharing_a_node_name_fails(stub, tmp_path):
    def check(match):
        with pytest.raises(BundleError, match=match):
            write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
        assert not list(tmp_path.iterdir())
    stub.network_json['features'].append(
        {'id': '/network/link/1', 'type': 'Feature', 'geometry': None,
         'properties': {'name': 'link 2', 'feature_type': 'link'}})
    check('link 2')
    stub.events.clear()
    stub.network_json['features'].pop()
    stub.add_node('link #1', '/resources/ConfluenceNodeModel')      # one name, as Veneer writes it
    stub.results[1] = ('link #1',) + stub.results[1][1:]
    check('same name as link 1')
    assert stub.events == []


@pytest.mark.parametrize('results', [None, [('link 1', 'Other', [1.0, 2.0, 3.0])]])
def test_a_run_that_reports_success_without_results_fails(stub, tmp_path, results):
    stub.results = results
    with pytest.raises(BundleError, match='result'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('change', [
    {'run_status': 'RunFailed'}, {'run_status': None}, {'run_status': ''}, {'end_date': '2007-01-04'}, {'result_units': 'ML'},
    {'results': [('link 1', 'Downstream Flow Volume', [1.0, float('nan'), 1.0])]}])
def test_incomplete_or_unexpected_results_fail(stub, tmp_path, change):
    for name, value in change.items():
        setattr(stub, name, value)
    with pytest.raises(BundleError):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    assert not list(tmp_path.iterdir())


def test_a_run_without_a_status_fails(stub, tmp_path):
    retrieve = stub.retrieve_run
    stub.retrieve_run = lambda: {'Results': retrieve()['Results']}
    with pytest.raises(BundleError, match='status'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    assert not list(tmp_path.iterdir())


def test_results_need_a_daily_model(stub, tmp_path):
    stub.timestep_seconds = 3600.0
    with pytest.raises(BundleError, match='daily'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    assert stub.events == []


def test_a_failed_run_fails(stub, tmp_path):
    stub.fail('run_model')
    with pytest.raises(BundleError, match='Source said no'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)


def test_saved_recorder_sets_are_cleared_before_the_run(stub, tmp_path):
    write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    record = ('record', [{'RecordingElement': 'Downstream Flow Volume'}], [{}])
    assert stub.events[-1] == 'run'
    assert set(map(str, stub.events[:-1])) == {
        'clear recorder sets', 'stop saving results', 'drop runs', str(record)}
    assert stub.events.index('clear recorder sets') < stub.events.index(record)


def test_results_that_would_still_be_saved_by_source_stop_the_run(stub, tmp_path):
    stub.still_saving = ['RunLogConfiguration']
    with pytest.raises(BundleError, match='RunLogConfiguration'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    assert 'run' not in stub.events


def test_private_text_in_a_project_to_be_run_is_found_before_it_is_changed(stub, tmp_path):
    stub.move_source('rain', 'C_Users_someone_rain_csv')
    with pytest.raises(BundleError, match='private text'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini', with_results=True)
    assert stub.events == []


def test_an_open_project_is_not_run_without_results(stub, tmp_path):
    write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert stub.events == []


# --- Private text


@pytest.mark.parametrize('text', ['x/STUB_USER/y', 'C:\\models\\x.csv', '\\\\server\\share'])
def test_private_text_anywhere_stops_the_export(stub, tmp_path, text):
    stub.set_param('A', 'note', text)
    with pytest.raises(BundleError, match='rr-M'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('text', [
    'c:/models/x.csv', 'file://server/share', '//server/share', 'stub_user\\x', '/home/STUB_USER',
    'see /home/STUB_USER for more', 'C%2Fdata%2FSTUB_USER%2Frain', 'D/Flow Models/Trial 2/rain',
    # A drive without its :, which Veneer leaves out of names
    'D\\data\\rain.csv', 'E/data/rain.csv', '/dataSources/E/data/north/rain.txt/Dry/rain',
    # Paths made into names: Source replaces \ and . with _, and Veneer leaves out :
    'C_Users_STUB_USER_rain_csv', 'c_users_stub_user', 'C-Users-STUB-USER-rain', 'C__Users__STUB_USER__rain',
    'E_work_STUB_USER_rain_csv', 'home_STUB_USER_rain', 'D_data_STUB_USER', 'D_data_north_STUB_USER',
    # Someone else's folder
    'C_Users_other_rain_csv', 'C-Users-other', 'c_users_other', 'C/Users/other/rain', 'C:_Users_Public_rain_csv',
    'C_Documents and Settings_other_rain_csv', 'C_Documents_and_Settings_other', 'C%2FUsers%2Fother%2Frain',
    'D_Flow Models_Trial 2_rain_csv', 'D_Flow_Models_Trial_2', 'C:_Program Files_Source_Veneer_exe'])
def test_private_text_in_other_forms_stops_the_export(stub, tmp_path, text):
    stub.set_param('A', 'note', text)
    with pytest.raises(BundleError) as e:
        write_bundle(stub, tmp_path/'m.zip', 'Mini')
    assert 'rr-M.csv.gz' in str(e.value) and unquote(text) in str(e.value) and 'ename the data source' in str(e.value)


def test_a_data_source_named_after_its_file_stops_the_export(stub, tmp_path):
    name = 'C_Users_STUB_USER_rain_csv'
    stub.series = {name: {'rain': [1.0, 2.0, 3.0]}}
    for row in stub.runoff:
        row.series = {'pet': [(name, 'rain')]}
    with pytest.raises(BundleError, match=name):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')


def test_private_text_in_json_stops_the_export(stub, tmp_path):
    stub.user = 'Zo\u00eb'                       # escaped in the file
    stub.add_node('Zo\u00eb\\rain', '/resources/ConfluenceNodeModel')
    with pytest.raises(BundleError, match='network.json'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')


def test_private_text_in_the_model_name_stops_the_export(stub, tmp_path):
    with pytest.raises(BundleError, match='manifest.json'):
        write_bundle(stub, tmp_path/'m.zip', 'C:\\models\\Mini')


@pytest.mark.parametrize('user, text', [
    ('sam', 'Sam Creek'), ('sam', 'Sam_Creek_rain'), ('sam', 'D_sample_rain_csv'), ('sam', 'D_data_samantha'), ('sam', 'Q_Sam'),
    ('sam', 'C_Users'), ('sam', 'Water_Users_North'), ('sam', 'Site C Users group'),
    ('al', 'InitialStoredMass/total'), ('ed', 'A - Ed Creek'), ('mo', 'Upper/Mo Creek'), ('', 'a/b'), (None, 'a_b'),
    ('sam', 'mm/day'), ('sam', 'C/N ratio'), ('sam', 'm/s/km 2.5'), ('sam', 'a.b/c.d/Default'), ('sam', 'http://example.org/x'), ('sam', 'Trial 2'), ('sam', 'Flow Models')])
def test_ordinary_names_are_fine(stub, tmp_path, user, text):
    stub.user = user; stub.set_param('A', 'note', text)
    write_bundle(stub, tmp_path/'m.zip', 'Mini')


def test_an_ordinary_name_that_looks_like_a_drive_folder_and_login_is_refused(stub, tmp_path):
    stub.user = 'sam'; stub.set_param('A', 'note', 'Zone_B_North_Sam')       # as the README says
    with pytest.raises(BundleError, match='Zone_B_North_Sam'):
        write_bundle(stub, tmp_path/'m.zip', 'Mini')


def test_login_that_matches_a_place_name_is_fine(stub, tmp_path):
    stub.user = 'sam'; stub.set_param('A', 'note', 'Sam Creek')
    write_bundle(stub, tmp_path/'m.zip', 'Mini')


@pytest.mark.parametrize('project', [None, '', 'Mini.rsproj', 'C:\\Mini.rsproj'])
def test_a_project_without_a_folder_of_its_own(stub, tmp_path, project):
    stub.project = project; stub.set_param('A', 'note', 'C, c/d and C_d')
    write_bundle(stub, tmp_path/'m.zip', 'Mini')


# --- The command


class StartedSource:
    """Stands in for a VeneerCmd with the project open."""
    pid = 4321
    failure = None

    def __init__(self, calls):
        self.calls = calls

    def wait(self):
        if self.failure:
            raise self.failure

    def client(self):
        return veneer.Veneer(port=9999)

    def stop(self):
        self.calls.append(('stop',))


@pytest.fixture
def started(stub, tmp_path, monkeypatch):
    """Stands in for a started Source. Returns what was started and stopped."""
    calls = []
    _project(tmp_path/'Mini.rsproj', 'Scenario 1')
    (tmp_path/'veneer.exe').write_text('')

    def start(exe, project, **kwargs):
        calls.append(('start', str(exe), str(project), kwargs))
        return StartedSource(calls)
    monkeypatch.setattr(veneer.bundle, 'start_source', start)
    monkeypatch.setattr(veneer.bundle, '_file_version', lambda path: '6.10.0.1' if path.name == 'RiverSystem.dll' else None)
    monkeypatch.setattr(veneer, 'Veneer', lambda port: calls.append(('connect', port)) or stub)
    return calls


def _project_args(folder, *more):
    return ['--project', str(folder/'Mini.rsproj'), '--veneer-exe', str(folder/'veneer.exe'),
            '--out', str(folder/'m.zip')] + list(more)


def test_command_opens_the_project_and_stops_what_it_started(started, tmp_path, capsys):
    assert main(_project_args(tmp_path, '--with-results')) == 0
    assert [c[0] for c in started] == ['start', 'connect', 'stop']
    # With the version, stopping it also deletes the copy of the project that this process left
    assert started[0] == ('start', str(tmp_path/'veneer.exe'), str(tmp_path/'Mini.rsproj'),
                          {'scenario': None, 'version': '6.10.0.1'})
    assert started[1] == ('connect', 9999)
    assert 'from the scenario Scenario 1' in capsys.readouterr().out
    with zipfile.ZipFile(tmp_path/'m.zip') as z:
        assert json.loads(z.read('manifest.json'))['model_name'] == 'Mini'
        assert 'results/units.json' in z.namelist()


def test_command_says_what_it_is_waiting_for(started, tmp_path, capsys, monkeypatch):
    said = []
    monkeypatch.setattr(StartedSource, 'wait', lambda self: said.append(capsys.readouterr().out))
    assert main(_project_args(tmp_path)) == 0
    assert 'Starting Source' in said[0] and 'The project is open' not in said[0]
    assert 'The project is open' in capsys.readouterr().out


@pytest.mark.parametrize('by_project', [True, False])
@pytest.mark.parametrize('encoding', ['cp1252', 'ascii'])
def test_a_name_the_console_cannot_show_does_not_fail_a_finished_export(
        stub, started, tmp_path, monkeypatch, capsys, by_project, encoding):
    stub.scenario = 'Sc\u0394nario'
    output = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    monkeypatch.setattr(sys, 'stdout', output)
    args = _project_args(tmp_path) if by_project else ['--port', '9950', '--out', str(tmp_path/'m.zip')]
    assert main(args) == 0
    assert b'Wrote' in output.buffer.getvalue() and b'Sc\\u0394nario' in output.buffer.getvalue()
    assert (tmp_path/'m.zip').exists() and 'failed' not in capsys.readouterr().err


@pytest.mark.parametrize('failure', [OSError(22, 'Invalid argument'), ValueError('I/O operation on closed file')])
def test_output_that_cannot_be_written_does_not_fail_a_finished_export(started, tmp_path, monkeypatch, capsys, failure):
    class Closed(io.StringIO):
        def write(self, text):
            raise failure
    monkeypatch.setattr(sys, 'stdout', Closed())
    assert main(_project_args(tmp_path)) == 0
    assert (tmp_path/'m.zip').exists() and 'failed' not in capsys.readouterr().err


def test_a_program_that_stops_reading_the_output_does_not_fail_a_finished_export():
    code = ("import sys, veneer.bundle as b; sys.stdin.read(); b._run = lambda args: ('m.zip', 'Scenario 1'); "
            "sys.exit(b.main(['--port', '1', '--out', 'm.zip']))")
    process = subprocess.Popen([sys.executable, '-c', code], cwd=str(Path(__file__).parents[1]), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process.stdout.close()
    process.stdin.close()               # only now does it go on to print
    assert process.stderr.read() == b'' and process.wait() == 0


def test_the_finished_zip_is_not_opened_again(started, tmp_path, monkeypatch):
    replace = os.replace

    def then_held(part, out):
        replace(part, out)
        monkeypatch.setattr(zipfile, 'ZipFile', lambda *args, **kwargs: pytest.fail('opened'))
    monkeypatch.setattr(os, 'replace', then_held)
    assert main(_project_args(tmp_path)) == 0


def test_command_stops_what_it_started_after_a_failure(stub, started, tmp_path, capsys):
    stub.fail('tabulate_inputs')
    assert main(_project_args(tmp_path)) == 1
    assert started[-1] == ('stop',)
    assert 'Source said no' in capsys.readouterr().err and not (tmp_path/'m.zip').exists()


def test_a_failure_to_stop_source_does_not_hide_how_the_export_ended(stub, started, tmp_path, monkeypatch, capsys, caplog):
    def cannot_stop(self):
        raise OSError('Access is denied')
    monkeypatch.setattr(StartedSource, 'stop', cannot_stop)

    assert main(_project_args(tmp_path)) == 0
    assert 'Wrote' in capsys.readouterr().out and (tmp_path/'m.zip').exists()
    record, = [r for r in caplog.records if r.levelname == 'WARNING']
    assert record.name == 'veneer.bundle'
    assert all(text in record.getMessage() for text in ('Could not stop Source', 'Access is denied', '4321'))

    caplog.clear(); stub.fail('tabulate_inputs')
    assert main(_project_args(tmp_path)) == 1
    assert 'Source said no' in capsys.readouterr().err and 'Could not stop Source' in caplog.text


def test_command_uses_an_open_project_without_stopping_it(started, tmp_path, capsys):
    assert main(['--port', '9950', '--out', str(tmp_path/'m.zip'), '--model-name', 'Trial']) == 0
    assert started == [('connect', 9950)]
    assert 'from the scenario Scenario 1' in capsys.readouterr().out
    with zipfile.ZipFile(tmp_path/'m.zip') as z:
        assert json.loads(z.read('manifest.json'))['model_name'] == 'Trial'


def test_command_reloads_data_only_in_a_project_it_opened(stub, started, tmp_path, capsys, caplog):
    stub.reloads = [DEFAULT]
    assert main(['--port', '9950', '--out', str(tmp_path/'m.zip')]) == 1
    assert 'Reload on Run' in capsys.readouterr().err and stub.events == []
    assert main(_project_args(tmp_path)) == 0
    assert stub.events == ['reload 0']
    assert 'Reloaded' in caplog.text             # shown to whoever runs the command


def test_an_open_project_that_was_never_saved_needs_a_name(stub, started, tmp_path, capsys):
    stub.project = None
    assert main(['--port', '9950', '--out', str(tmp_path/'m.zip')]) == 1
    assert '--model-name' in capsys.readouterr().err


@pytest.mark.parametrize('failure', [
    RuntimeError('Timed out\n  after a while'), OSError('no such program'), KeyError('port')])
def test_any_failure_is_one_line(started, tmp_path, capsys, monkeypatch, failure):
    def start(*args, **kwargs):
        raise failure
    monkeypatch.setattr(veneer.bundle, 'start_source', start)
    assert main(_project_args(tmp_path)) == 1
    err = capsys.readouterr().err
    assert err.count('\n') == 1 and err.strip()


@pytest.mark.parametrize('missing', ['Mini.rsproj', 'veneer.exe'])
def test_missing_files_are_reported_before_starting(started, tmp_path, capsys, missing):
    (tmp_path/missing).unlink()
    assert main(_project_args(tmp_path)) == 1
    assert missing in capsys.readouterr().err and started == []


def test_a_destination_that_does_not_exist_is_reported_before_starting(started, tmp_path, capsys):
    args = _project_args(tmp_path); args[-1] = str(tmp_path/'nowhere'/'m.zip')
    assert main(args) == 1
    assert 'nowhere' in capsys.readouterr().err and started == []


def test_a_project_that_source_cannot_open_is_reported_without_its_folder(started, tmp_path, capsys, monkeypatch):
    reason = "Could not load 'C:\\Users\\someone\\Mini.rsproj'"
    monkeypatch.setattr(StartedSource, 'failure', SourceStartError(reason, True, ['Opening', reason]))
    assert main(_project_args(tmp_path)) == 1
    err = capsys.readouterr().err
    assert "Source couldn't open the project: Could not load 'Mini.rsproj'" in err and started[-1] == ('stop',)


def test_the_command_writes_over_neither_the_project_nor_another_file(started, tmp_path, capsys, monkeypatch):
    project = tmp_path/'Mini.rsproj'
    before = project.read_bytes()
    (tmp_path/'notes.txt').write_text('mine')
    for out in [project, tmp_path/'notes.txt'] + _other_paths(tmp_path, monkeypatch):
        args = _project_args(tmp_path); args[-1] = str(out)
        assert main(args) == 1
        assert ("isn't a zip file" if out == tmp_path/'notes.txt' else 'is the project being exported') in capsys.readouterr().err
    assert main(['--port', '9950', '--out', str(project)]) == 1
    assert started == [] and project.read_bytes() == before and (tmp_path/'notes.txt').read_text() == 'mine'


# --- Several scenarios


@pytest.fixture
def two_scenarios(stub, started, tmp_path):
    stub.scenarios = ['Old', 'Calibrated; 2']
    _project(tmp_path/'Mini.rsproj', *stub.scenarios)


def test_one_of_several_scenarios_is_never_chosen_silently(two_scenarios, started, tmp_path, capsys):
    assert main(_project_args(tmp_path)) == 1
    err = capsys.readouterr().err
    assert 'has 2 scenarios: Old; Calibrated; 2. Choose one with --scenario NAME' in err
    assert started == [] and not (tmp_path/'m.zip').exists()


def test_the_scenario_asked_for_is_exported(two_scenarios, stub, started, tmp_path, capsys):
    stub.scenario = 'Calibrated; 2'
    assert main(_project_args(tmp_path, '--scenario', 'Calibrated; 2')) == 0
    assert started[0][3]['scenario'] == 'Calibrated; 2'
    assert 'from the scenario Calibrated; 2' in capsys.readouterr().out
    with zipfile.ZipFile(tmp_path/'m.zip') as z:
        assert json.loads(z.read('run_config.json'))['scenario'] == 'Calibrated; 2'


def test_an_unknown_scenario_is_refused_with_the_list(two_scenarios, started, tmp_path, capsys):
    assert main(_project_args(tmp_path, '--scenario', 'calibrated')) == 1
    err = capsys.readouterr().err
    assert 'no scenario named calibrated' in err and 'Old; Calibrated; 2' in err and started == []


def test_a_scenario_whose_name_is_a_number_is_asked_for_by_position(stub, started, tmp_path):
    _project(tmp_path/'Mini.rsproj', '2', '1'); stub.scenario = '1'
    assert main(_project_args(tmp_path, '--scenario', '1')) == 0
    assert started[0][3]['scenario'] == '2'


def test_two_scenarios_of_one_name_cannot_be_told_apart(started, tmp_path, capsys):
    _project(tmp_path/'Mini.rsproj', 'Same', 'Same')
    assert main(_project_args(tmp_path, '--scenario', 'Same')) == 1
    err = capsys.readouterr().err
    assert 'more than one scenario named Same' in err and '--port' in err and started == []


def test_another_scenario_than_the_one_asked_for_is_refused(two_scenarios, started, tmp_path, capsys):
    assert main(_project_args(tmp_path, '--scenario', 'Old')) == 1
    assert 'opened the scenario Scenario 1, not Old' in capsys.readouterr().err and started[-1] == ('stop',)
    assert not (tmp_path/'m.zip').exists()


def test_scenarios_that_the_project_file_does_not_name(stub, started, tmp_path, capsys):
    _project(tmp_path/'Mini.rsproj')
    assert main(_project_args(tmp_path, '--scenario', 'Old')) == 1
    assert "can't be read" in capsys.readouterr().err and started == []
    assert main(_project_args(tmp_path)) == 0
    stub.scenarios = ['Scenario 1', 'Calibrated']
    assert main(_project_args(tmp_path)) == 1
    err = capsys.readouterr().err
    assert '2 scenarios: Scenario 1; Calibrated' in err and '--port' in err


def test_results_need_project(tmp_path):
    with pytest.raises(SystemExit) as e: main(['--port', '1', '--with-results', '--out', str(tmp_path/'m.zip')])
    assert e.value.code == 2


@pytest.mark.parametrize('args', [
    [], ['--port', '1'], ['--out', 'm.zip'], ['--project', 'a', '--out', 'm.zip'],
    ['--port', '1', '--project', 'a', '--veneer-exe', 'b', '--out', 'm.zip'],
    ['--port', '1', '--veneer-exe', 'b', '--out', 'm.zip'], ['--port', '1', '--scenario', 'b', '--out', 'm.zip']])
def test_bad_arguments(args):
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 2


def test_command_reports_failure(tmp_path, capsys):
    assert main(['--port', '1', '--out', str(tmp_path/'m.zip')]) == 1
    assert 'Could not connect' in capsys.readouterr().err
