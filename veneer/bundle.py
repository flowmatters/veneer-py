'''
Export a Source project's configuration for import into another system (Ockwa).

BundleExtractor writes the tables SourceExtractor does for the network, runoff, constituent
generation and routing, and adds what an importer needs in order to run the same model: the
time series and functions behind each model input and parameter, the series themselves, and
the period, time step and input set the project is set to run with.

An export is complete or it fails: anything Source doesn't answer in full raises BundleError.
'''
import copy
import logging

import pandas as pd

from veneer.extract_config import SourceExtractor
from veneer.general import _veneer_url_safe_id_string, parse_veneer_date
from veneer.utils import _unicode_literal

logger = logging.getLogger(__name__)

DATA_SOURCE_PREFIX = '/dataSources/'

# Lists every use of a time series or function in the scenario, as
# ['time series' or 'function', kind of owner, its position among the functional units or links,
# element, property, data source/series or function, whether the series is the one Source uses].
#
# The uses come from Source's data and function managers, which hold them for every kind of
# object. The kind is runoff, routing or link for the objects the exported tables cover, gauge
# for a gauge's model (positioned among the nodes), and other for everything else, whose
# elements are looked up only to name them.
#
# Veneer's own lookup reports only the first series attached to a property, and names it as
# the data source does. An input set can hold a different column under that name, in which
# case Veneer would return that column's values, not the ones Source runs with.
USES_SCRIPT = '''
import RiverSystem.Nodes.Gauge.GaugeNodeModel as GaugeNodeModel
owners = {}

def other(target, name):
    if target is not None:
        owners[target] = ['other', -1, name]

def each(target, name):
    return getattr(target, name, None) or []

network = scenario.Network
for element in network.ConstituentsManagement.Elements:
    name = 'constituents of %%s' %% element.DisplayName
    data = getattr(element, 'Data', None)
    for model in each(data, 'ProcessingModels'):
        other(model.Model, name + ' / ' + model.Constituent.Name)
    for played in each(data, 'ConstituentPlayedValues'):
        other(played, name + ' / ' + played.Constituent.Name)
    for unit in each(element, 'FunctionalUnitData'):
        for model in each(unit, 'ConstituentModels'):
            for source in each(model, 'ConstituentSources'):
                other(source.GenerationModel,
                      name + ' / ' + unit.DisplayName + ' / ' + model.Constituent.Name)
for variable in network.FunctionManager.Variables:
    other(variable, 'variable ' + variable.Name)
for position, node in enumerate(network.Nodes):
    other(node, 'node ' + node.Name)
    other(node.NodeModel, 'node ' + node.Name)
    if isinstance(node.NodeModel, GaugeNodeModel):
        owners[node.NodeModel] = ['gauge', position, 'node ' + node.Name]
units = 0
for c in network.Catchments:
    other(c, 'catchment ' + c.DisplayName)
    other(getattr(c, 'characteristics', None), 'catchment ' + c.DisplayName)
    for fu in c.FunctionalUnits:
        name = c.DisplayName + ' / ' + fu.definition.Name
        other(fu, 'functional unit ' + name)
        if fu.rainfallRunoffModel is not None:
            owners[fu.rainfallRunoffModel] = ['runoff', units, name]
        units += 1
for position, link in enumerate(network.Links):
    owners[link] = ['link', position, link.DisplayName]
    if link.FlowRouting is not None:
        owners[link.FlowRouting] = ['routing', position, link.DisplayName]

def describe(what, usage, name, same):
    ri = usage.ReflectedItem
    target = None if ri is None else ri.TargetObject
    prop = 'an unknown property' if ri is None or ri.Member is None else ri.Member.Name
    if target is None:
        owner = ['other', -1, usage.Name or 'an unknown object']
    elif target in owners:
        owner = owners[target]
    else:
        owner = ['other', -1, usage.Name or 'an object of type ' + target.GetType().FullName]
    return [what] + owner + [prop, name, same]

def safe(name):
    return name.replace('#', '').replace('/', '%%2F').replace(':', '')

def name_of(item):
    return item.Data.TimeSeries.name if item.DataInformation is None else item.DataInformation.Name

input_set = [s for s in network.InputSets if s.Name == %s][0]
result = []
for group in network.DataManager.DataGroups:
    items = [i for i in group.InputSetItems if input_set in list(i.InputSets)]
    for detail in group.DataDetails:
        named = [d for i in items for d in i.DataSource.Data if safe(name_of(d)) == safe(detail.Name)]
        for usage in detail.Usages:
            same = True
            if named and usage.ReflectedItem is not None:
                used = network.DataManager.GetUsedTimeSeries(input_set, usage.ReflectedItem)
                same = named[0].Data.TimeSeries is used
            result.append(describe('time series', usage, group.Name + '/' + detail.Name, same))
for function in network.FunctionManager.Functions:
    for usage in function.Usages:
        result.append(describe('function', usage, function.FullName, True))
'''

# Lists each gauge as [its position among the nodes, name, UnaccountedDifferenceMode as text].
# With that mode on, a gauge replaces the simulated flow with its GaugingFlow, whether or not
# a time series supplies it. With it off, GaugingFlow doesn't affect the simulation.
GAUGES_SCRIPT = '''
import RiverSystem.Nodes.Gauge.GaugeNodeModel as GaugeNodeModel
result = []
for position, node in enumerate(scenario.Network.Nodes):
    if isinstance(node.NodeModel, GaugeNodeModel):
        try:
            mode = str(node.NodeModel.UnaccountedDifferenceMode)
        except Exception:
            mode = ''
        result.append([position, node.Name, mode])
'''


class BundleError(RuntimeError):
    '''The project can't be exported completely.'''


def _query(name, fn, *args, **kwargs):
    '''Call fn, reporting any failure as a BundleError naming the query.'''
    try:
        return fn(*args, **kwargs)
    except BundleError:
        raise
    except Exception as e:
        raise BundleError('%s failed: %s' % (name, e)) from e


def _without_repeats(values):
    return list(dict.fromkeys(values))


def _checked(source, models, members):
    '''
    A copy of source whose property queries must return one value for each model that has the
    property.

    Source skips an element whose value can't be read, and veneer-py pairs the values left
    with models by position, so any other number of values would go to the wrong elements.

    models: the model type of each element. members: model type -> names of its members.
    '''
    known = set(name for names in members.values() for name in names)

    def checked(getter):
        def get(parameter, *args, **kwargs):
            values = getter(parameter, *args, **kwargs)
            member = parameter.split('.')[0]
            if member in known:
                having = [m for m in models if m is not None and member in members[m]]
                if len(values) != len(having):
                    raise BundleError('%s of %s: Source returned %d values for %d models' % (
                        parameter, ', '.join(_without_repeats(having)), len(values), len(having)))
            return values
        return get

    result = copy.copy(source)
    for name in ('get_param_values', 'get_data_sources', 'get_functions'):
        setattr(result, name, checked(getattr(source, name)))
    return result


class BundleExtractor(SourceExtractor):
    def extract_source_config(self):
        self.current_dest = self.dest
        self._ensure()

        self.progress('Getting data sources')
        self.data_sources = _query('data_sources', self.v.data_sources)
        self.input_set = self._current_input_set()

        self._extract_run_configuration()
        self._extract_structure()
        runoff = self._extract_runoff_configuration()
        self._extract_generation_configuration()
        links = self._extract_routing_configuration()
        self._check_uses({'runoff': runoff, 'routing': links, 'link': links})
        self._extract_input_series(set(runoff['time series'].values()))

    def _current_input_set(self):
        model = self.v.model
        name = _query('current_input_set', model.simulation.current_input_set)
        # With none selected, Source runs with the default set
        name = name or _query('default input set', model.get, 'scenario.Network.DefaultInputSet.Name')
        # Input sets are looked up by name, or by the name as Veneer writes it in a url
        names = model.simplify_response(_query(
            'input sets', model._safe_run, 'result = [s.Name for s in scenario.Network.InputSets]')['Response'])
        alike = [n for n in names if _veneer_url_safe_id_string(n) == _veneer_url_safe_id_string(name)]
        if len(alike) != 1:
            raise BundleError('The project has %d input sets named %s, not one' % (len(alike), name))
        return name

    def _extract_run_configuration(self):
        def get(expression):
            return _query(expression, self.v.model.get, expression)

        config = 'scenario.CurrentConfiguration.'
        seconds = float(get(config + 'TimeStep.GetTimeSpan().TotalSeconds'))
        self.write_json('run_config', {
            'scenario': get('scenario.Name'),
            'input_set': self.input_set,
            # Formatted by Source: str() of a date depends on the computer's locale
            'start_date': get(config + 'StartDate.ToString("yyyy-MM-dd")'),
            'end_date': get(config + 'EndDate.ToString("yyyy-MM-dd")'),
            'time_step': get(config + 'TimeStep.Name'),
            'timestep_seconds': int(seconds) if seconds.is_integer() else seconds,
        })

    def _check_gauges(self):
        '''
        Returns the positions of the gauges that leave flow alone, and what is wrong with the rest.
        '''
        model = self.v.model
        script = model._init_script() + GAUGES_SCRIPT
        response = _query('gauges', model._safe_run, script)['Response']

        passive = set()
        problems = []
        for position, name, mode in model.simplify_response(response):
            if mode == 'False':
                passive.add(position)
            elif mode == 'True':
                problems.append('gauge %s adjusts flow to match observations (UnaccountedDifferenceMode is on), '
                                'which Ockwa can\'t reproduce' % name)
            else:
                problems.append('gauge %s may adjust flow to match observations: its UnaccountedDifferenceMode '
                                'is %r, not on or off' % (name, mode))
        return passive, problems

    def _check_uses(self, exported):
        '''
        Refuse a project with gauges that adjust flow, or that uses a time series or function
        anywhere the exported tables don't state it, listing every such gauge and use.

        exported: kind of owner -> what _extract_models_and_parameters returned for its models.
        '''
        model = self.v.model
        script = model._init_script() + USES_SCRIPT % _unicode_literal(self.input_set)
        response = _query('uses of time series and functions', model._safe_run, script)['Response']

        passive_gauges, problems = self._check_gauges()
        covered = {}
        for what, kind, position, element, prop, name, is_used in model.simplify_response(response):
            if kind in exported:
                covered.setdefault((what, kind, position, element, prop), []).append((name, is_used))
            elif (what, kind, prop) == ('time series', 'gauge', 'GaugingFlow') and position in passive_gauges:
                logger.warning('%s has observed flow (time series %s). It doesn\'t affect the simulation, '
                               'and the observations are not exported.', element, name)
            else:
                problems.append('%s of %s: %s %s is on something the export doesn\'t cover' % (
                    prop, element, what, name))

        for (what, kind, position, element, prop), uses in covered.items():
            names = ', '.join(name for name, _ in uses)
            # The link's own properties are reached through its routing model
            column = 'link.' + prop if kind == 'link' else prop
            if (position, column) not in exported[kind][what]:
                problem = '%s %s is on a property not listed as an input%s of its model' % (
                    what, names, ' or parameter' if what == 'function' else '')
            elif len(uses) > 1:
                problem = 'several %s apply: %s' % ('functions' if what == 'function' else what, names)
            elif not uses[0][1]:
                problem = 'in input set %s, Source runs with a different column of the data source from %s' % (
                    self.input_set, names)
            else:
                continue
            problems.append('%s of %s: %s' % (prop, element, problem))

        if problems:
            raise BundleError('The project can\'t be exported completely (%d problem(s)): %s' % (
                len(problems), '; '.join(problems)))

    def _extract_structure(self):
        catchments = self.v.model.catchment
        fus = _query('get_functional_unit_types', catchments.get_functional_unit_types)
        constituents = _query('get_constituents', self.v.model.get_constituents)
        sources = _query('get_constituent_sources', self.v.model.get_constituent_sources)
        if len(sources) != 1:
            raise BundleError('Expected one constituent source, but the project has %d: %s' % (
                len(sources), ', '.join(sources)))
        _query('ResetAssuranceManager', self.v.model._safe_run, 'scenario.Network.ResetAssuranceManager()')

        self.write_json('constituents', constituents)
        self.write_json('fus', _without_repeats(fus))
        self.write_json('network', _query('network', self.v.retrieve_json, '/network'))
        self.write_csv('fu_areas', self._functional_unit_areas(catchments.functional_units))

    def _functional_unit_areas(self, units):
        names = list(_query('functional unit names', units.enumerate_names))
        areas = _query('areaInSquareMeters', units.get_param_values, 'areaInSquareMeters')
        if len(areas) != len(names):
            raise BundleError('areaInSquareMeters: Source returned %d values for %d functional units' % (
                len(areas), len(names)))
        table = pd.DataFrame(names, columns=['Catchment', 'Functional Unit'])
        table['area'] = areas
        # Fails if a catchment has two units, or the project two catchments, of one name
        return _query('Tabulating functional unit areas', table.pivot,
                      index='Catchment', columns='Functional Unit', values='area')

    def _extract_runoff_configuration(self):
        return self._extract_models_and_parameters('catchment.runoff', 'runoff_models', 'rr', attachments=True)

    def _extract_routing_configuration(self):
        routing = self._extract_models_and_parameters('link.routing', 'routing_models', 'fr', attachments=True)
        self._extract_models_and_parameters('link.constituents', 'transportmodels', 'cr')
        return routing

    def _extract_models_and_parameters(self, path, model_fn, param_prefix, attachments=False, **kwargs):
        '''
        Write the table of models, and for each model type its parameter values and scalar
        input values and, with attachments, the time series and functions attached to it.

        With attachments, returns the paths in the time series tables and the names in the function
        tables, each by the position of the element among all of them and the property's name.
        '''
        self.progress('Getting %s' % path)
        source = self.v.model
        for p in path.split('.'):
            source = getattr(source, p)
        ids = source.name_columns

        names = [tuple(n) for n in _query('enumerate_names', source.enumerate_names, **kwargs)]
        models = list(_query('get_models', source.get_models, skip_nulls=False, **kwargs))
        if len(names) != len(models):
            raise BundleError('%s: Source returned %d names for %d models' % (path, len(names), len(models)))
        self.write_csv(model_fn, pd.DataFrame(
            [n + (m,) for n, m in zip(names, models)], columns=ids + ['model']))

        types = _without_repeats(m for m in models if m is not None)
        find = self.v.model
        inputs = {m: _query('find_inputs', find.find_inputs, m) for m in types}
        parameters = {m: _query('find_parameters', find.find_parameters, m) for m in types}
        either = {m: _without_repeats(inputs[m] + parameters[m]) for m in types}
        members = {m: _query('find_properties', find.find_properties, m) for m in types}
        source = _checked(source, models, members)

        def write(prefix, properties, name, tabulate, *args, **options):
            '''Write a table for each model type, with a row per element and a column per property.'''
            tables = _query(name, tabulate, *args, **dict(kwargs, **options))
            for m in types:
                table = tables[m]
                missing = [p for p in properties[m] if p not in table.columns]
                if missing:
                    raise BundleError('%s of %s: Source returned nothing for %s' % (
                        name, m, ', '.join(missing)))
                if len(table) != models.count(m):
                    raise BundleError('%s of %s: %d rows for %d models' % (
                        name, m, len(table), models.count(m)))
                self.write_csv('%s-%s' % (prefix, m), table[ids + properties[m]])
            return tables

        write(param_prefix, parameters, 'tabulate_parameters', source.tabulate_parameters)
        write(param_prefix + 'i', inputs, 'tabulate_input_values', source.tabulate_input_values)
        if not attachments:
            return None

        series = write(param_prefix + '-inputs', inputs, 'tabulate_inputs', source.tabulate_inputs,
                       input_set=self.input_set)
        # tabulate_functions covers inputs only
        functions = write(param_prefix + '-functions', either, 'get_functions', source._tabulate_properties,
                          lambda m: either[m], source.get_functions)

        def attached(tables, properties):
            return {(position, p): name for m in types for p in properties[m]
                    for position, name in zip([i for i, other in enumerate(models) if other == m], tables[m][p])
                    if name}
        return {'time series': attached(series, inputs), 'function': attached(functions, either)}

    def _extract_input_series(self, paths):
        self.progress('Getting input time series')
        columns = []
        metadata = {}
        for path in sorted(paths):
            series, metadata[path] = self._input_series(path)
            columns.append(series)
        table = _query('Combining the input time series', pd.concat, columns, axis=1) \
            if columns else pd.DataFrame()
        table.index.name = 'Date'
        self.write_csv('input_series', table)
        self.write_json('input_series', metadata)

    def _input_series(self, path):
        '''The series at a data source path, named by that path, and its metadata.'''
        group, item = self._split_path(path)
        summary = self._series_summary(path, group, item)
        # data_source_item escapes none of these. Veneer decodes a url twice (once, without
        # double_escape_slashes) and then compares names, in which a / is written %2F, except
        # that a data source's folders are separated by / itself.
        double = self.v.double_escape_slashes
        group, item, input_set = [
            n.replace('%', '%2525' if double else '%25').replace('?', '%3F')
            for n in (group, item, _veneer_url_safe_id_string(self.input_set))]
        group = group.replace('/', '%252F' if double else '%2F')
        frame = _query('Getting series %s' % path, self.v.data_source_item, group, item, input_set=input_set)
        if len(frame.columns) != 1:
            raise BundleError('%s: expected one time series, but Veneer returned %d' % (path, len(frame.columns)))

        if not len(frame):
            raise BundleError('%s: the time series is empty' % path)

        column = frame.columns[0]
        period = (frame.index[0], frame.index[-1])
        expected = (parse_veneer_date(summary['StartDate']), parse_veneer_date(summary['EndDate']))
        if period != expected:
            raise BundleError('%s: Veneer returned %s to %s, but the series covers %s to %s' % (
                (path,) + period + expected))
        # The summary also holds the file the series came from: copy named fields only
        return frame[column].rename(path), {
            'units': frame.attrs['units'][column],
            'start': period[0].strftime('%Y-%m-%d'),
            'end': period[1].strftime('%Y-%m-%d'),
            'time_step': summary['TimeStep'],
            'no_data_value': summary['NoDataValue'],
        }

    def _split_path(self, path):
        '''
        The data source, with any folders, and series named by /dataSources/<source>/<input set>/<series>.
        '''
        # Veneer escapes a / in the series name, but not in the others
        source, _, item = path.rpartition('/')
        input_set = '/' + self.input_set
        if not source.startswith(DATA_SOURCE_PREFIX) or not source.endswith(input_set):
            raise BundleError('%s is not a time series in input set %s' % (path, self.input_set))
        return source[len(DATA_SOURCE_PREFIX):-len(input_set)], item

    def _series_summary(self, path, group, item):
        matches = [
            detail['TimeSeries']
            for source in self.data_sources if source['id'] == DATA_SOURCE_PREFIX + group
            for input_set in source['Items'] if self.input_set in input_set['InputSets']
            for detail in input_set['Details'] if _veneer_url_safe_id_string(detail['Name']) == item]
        if len(matches) != 1:
            raise BundleError('%s: data source %s has %d series of that name in input set %s, not one' % (
                path, group, len(matches), self.input_set))
        return matches[0]
