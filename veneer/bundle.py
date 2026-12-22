'''
Export a Source project's configuration for import into another system (Ockwa).

BundleExtractor writes the tables SourceExtractor does for the network, runoff, constituent
generation and routing, and adds what an importer needs in order to run the same model: the
time series and functions behind each model input and parameter, the series themselves, and
the period, time step and input set the project is set to run with.

An export is complete or it fails: anything Source doesn't answer in full raises BundleError.
'''
import copy

import pandas as pd

from veneer.extract_config import SourceExtractor
from veneer.general import _veneer_url_safe_id_string, parse_veneer_date
from veneer.utils import _unicode_literal

DATA_SOURCE_PREFIX = '/dataSources/'

# Lists every use of a time series by a runoff model, link or link routing model, as
# [kind of owner, its position among the functional units or links, element, property,
# data source/series, whether the series is the one Source uses].
# Veneer's own lookup reports only the first series attached to a property, and names it as
# the data source does. An input set can hold a different column under that name, in which
# case Veneer would return that column's values, not the ones Source runs with.
SERIES_USED_SCRIPT = '''
owners = {}
units = 0
for c in scenario.Network.Catchments:
    for fu in c.FunctionalUnits:
        if fu.rainfallRunoffModel is not None:
            owners[fu.rainfallRunoffModel] = ['runoff', units, c.DisplayName + ' / ' + fu.definition.Name]
        units += 1
for position, link in enumerate(scenario.Network.Links):
    owners[link] = ['link', position, link.DisplayName]
    if link.FlowRouting is not None:
        owners[link.FlowRouting] = ['routing', position, link.DisplayName]

def safe(name):
    return name.replace('#', '').replace('/', '%%2F').replace(':', '')

def name_of(item):
    return item.Data.TimeSeries.name if item.DataInformation is None else item.DataInformation.Name

input_set = [s for s in scenario.Network.InputSets if s.Name == %s][0]
manager = scenario.Network.DataManager
result = []
for group in manager.DataGroups:
    items = [i for i in group.InputSetItems if input_set in list(i.InputSets)]
    for detail in group.DataDetails:
        same = None
        for usage in detail.Usages:
            ri = usage.ReflectedItem
            if ri is None or ri.TargetObject not in owners:
                continue
            if same is None:
                named = [d for i in items for d in i.DataSource.Data if safe(name_of(d)) == safe(detail.Name)]
                used = manager.GetUsedTimeSeries(input_set, ri)
                same = len(named) == 0 or named[0].Data.TimeSeries is used
            result.append(owners[ri.TargetObject] + [ri.Member.Name, group.Name + '/' + detail.Name, same])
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
        uses = self._series_used()
        self._extract_structure()
        runoff_series = self._extract_runoff_configuration()
        self._extract_generation_configuration()
        link_series = self._extract_routing_configuration()
        self._check_series_exported(uses, runoff_series, link_series)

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

    def _series_used(self):
        '''
        The uses SERIES_USED_SCRIPT lists, refusing any the inputs tables would state wrongly.
        '''
        model = self.v.model
        script = model._init_script() + SERIES_USED_SCRIPT % _unicode_literal(self.input_set)
        response = _query('time series in use', model._safe_run, script)['Response']

        uses = model.simplify_response(response)
        series_for = {}
        for kind, position, element, prop, series, _ in uses:
            series_for.setdefault((kind, position, element, prop), []).append(series)
        for (_, _, element, prop), series in series_for.items():
            if len(series) > 1:
                raise BundleError('%s of %s is fed by several time series: %s' % (
                    prop, element, ', '.join(series)))
        for _, _, element, prop, series, is_used in uses:
            if not is_used:
                raise BundleError(
                    '%s of %s: in input set %s, Source runs with a different column of the data source '
                    'from the one named %s' % (prop, element, self.input_set, series))
        return uses

    def _check_series_exported(self, uses, runoff_series, link_series):
        '''
        Refuse a project with a series on a property that isn't in the inputs tables: they
        cover only the inputs veneer-py knows of for each model type.
        '''
        for kind, position, element, prop, series, _ in uses:
            exported = runoff_series if kind == 'runoff' else link_series
            # The link's own properties are reached through its routing model
            column = 'link.' + prop if kind == 'link' else prop
            if (position, column) not in exported:
                raise BundleError('%s of %s is fed by the time series %s, but is not listed as an input of '
                                  'its model, so the export would leave it out' % (prop, element, series))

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
        inputs = self._extract_models_and_parameters(
            'catchment.runoff', 'runoff_models', 'rr', attachments=True)
        self.progress('Getting input time series')
        self._extract_input_series(set(inputs.values()))
        return inputs

    def _extract_routing_configuration(self):
        inputs = self._extract_models_and_parameters('link.routing', 'routing_models', 'fr', attachments=True)
        self._extract_models_and_parameters('link.constituents', 'transportmodels', 'cr')
        return inputs

    def _extract_models_and_parameters(self, path, model_fn, param_prefix, attachments=False, **kwargs):
        '''
        Write the table of models, and for each model type its parameter values and scalar
        input values and, with attachments, the time series and functions attached to it.

        Returns the data source paths in the time series tables, by the position of the element
        among all of them and the input's name.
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
            return {}

        series = write(param_prefix + '-inputs', inputs, 'tabulate_inputs', source.tabulate_inputs,
                       input_set=self.input_set)
        # tabulate_functions covers inputs only
        write(param_prefix + '-functions', either, 'get_functions', source._tabulate_properties,
              lambda m: either[m], source.get_functions)
        positions = {m: [i for i, other in enumerate(models) if other == m] for m in types}
        return {(position, p): path for m in types for p in inputs[m]
                for position, path in zip(positions[m], series[m][p]) if path}

    def _extract_input_series(self, paths):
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
