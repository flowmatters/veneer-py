'''
Export a Source project's configuration for import into another system (Ockwa).

BundleExtractor writes the tables SourceExtractor does for the network, runoff, constituent
generation and routing, and adds what an importer needs in order to run the same model: the
time series and functions behind each model input and parameter, the series themselves, and
the period, time step and input set the project is set to run with.

An export is complete or it fails: anything Source doesn't answer in full raises BundleError. What the
user should know about a finished one is in the warnings of its run_config.json.

write_bundle writes the export of an open project as one zip file. As a command:

    python -m veneer.bundle --project Model.rsproj --veneer-exe FlowMatters.Source.VeneerCmd.exe --out Model.zip
'''
import argparse
import copy
import errno
import gzip
import hashlib
import json
import logging
import ntpath
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests

import veneer
from veneer.bundle_scripts import (
    GAUGES_SCRIPT, MODEL_FACTS_SCRIPT, OWNERS_SCRIPT, RELOAD_SCRIPT, RUNOFF_ENTRY_SCRIPT, SCENARIOS_SCRIPT,
    START_CHANGES_SCRIPT, STOP_SAVING_SCRIPT, UNSTATED_SCRIPT, USED_ITEMS_SCRIPT, USES_SCRIPT)
from veneer.extract_config import SourceExtractor
from veneer.general import _veneer_url_safe_id_string, parse_veneer_date
from veneer.source_install import NotAProject, _file_version, read_project
from veneer.source_process import SourceStartError, UnknownScenario, scenario_argument, start_source
from veneer.utils import _unicode_literal

logger = logging.getLogger(__name__)

# 2.1.0 says of plugins and constituents what stopped the export before, in the warnings, and keeps
# those to the limits below. An export of 2.1.0 has no constituent filter that changes the flow
BUNDLE_SCHEMA_VERSION = '2.1.0'

# Whatever reads the export can refuse more than these: names in a warning, characters in a name or a
# message, and bytes in all of run_config.json. Nor are there ever more than 100 warnings
MAX_WARNING_NAMES = 10000
MAX_WARNING_TEXT = 1000
MAX_RUN_CONFIG_BYTES = 4000000

# The warning whose names must all be there in full. Without them, a model without tables looks like a
# damaged export
NEVER_SHORTENED = 'settings_not_exported'

MANIFEST = 'manifest.json'

DATA_SOURCE_PREFIX = '/dataSources/'

SINGLE_RUN = 'RiverSystem.MultiRunning.SingleConfiguration'

FLOW_LABEL = 'downstream_flow_volume'

# What to say of each kind of setting that UNSTATED_SCRIPT reports
UNSTATED = {
    'link off': 'deactivated links, which don\'t route flow and lose the runoff from their catchment',
    'node off': 'deactivated nodes, which leave out what the node does, or the flow of all but one link',
    'splits flow': 'confluences or gauges that also split flow, or have more than one link downstream',
    'analytical': 'links set to use the analytical solution of storage routing, a different calculation that ignores '
                  'the runoff from their catchment',
    'piecewise': 'links whose storage routing uses a table of travel times (a piecewise relationship)',
    'losses': 'links with losses or gains that depend on the flow',
    'rating curve': 'links with a rating curve that gives them dead storage, or a surface for rain or evaporation',
    'lag storage': 'links with lag routing that hold water at the start of the run',
    'unit off': 'functional units that are switched off, which give no runoff',
    'shared link': 'catchments whose runoff Source ignores, as another catchment is on the same link',
    'aggregated': 'input time series with a shorter time step than the run, which Source aggregates in a way the '
                  'export doesn\'t state (use series with the time step of the run)',
    'not aggregated': 'input time series with a shorter time step than the run and no aggregation method, so Source '
                      'won\'t run the project (use series with the time step of the run)',
    'unclear step': 'input time series with a time step, eg an irregular one, that can\'t be compared with the run\'s '
                    '(use series with the time step of the run)',
}

# The warnings that go in run_config.json, by code. Each comes with a list of the names it is about,
# which the message doesn't repeat
WARNINGS = {
    'unrecognised_plugins': 'The project uses plugin models that the export doesn\'t recognise. The export can\'t tell '
                            'what they change, so the flows in Ockwa may differ from Source.',
    'plugins_on_links': 'These links have a model from a plugin, which can change the link during a run. It is not '
                        'exported, so the flows in these links and downstream may differ from Source.',
    'plugins_on_catchments': 'These catchments have a model from a plugin, which can change their flow during a run. It '
                             'is not exported, so the flows from these catchments and downstream may differ from Source.',
    'plugin_types_on_elements': 'These are the plugin models on links and catchments.',
    'plugin_inputs': 'These time series or functions are used by a plugin model that the export doesn\'t recognise. They '
                     'are not exported.',
    'constituent_filters': 'The project has constituent filter models of these types. None is of the kind that Source lets '
                           'change the flow. Their settings are not exported.',
    'plugin_constituent_models': 'These types of constituent model are from a plugin. The export can\'t tell whether they '
                                 'change the flow, so the flows may differ from Source.',
    'in_stream_models_unread': 'The in-stream constituent models in these kinds of data can\'t be read in this version of '
                               'Source. The export can\'t tell whether any is from a plugin that changes the flow, so the '
                               'flows may differ from Source.',
    'settings_not_exported': 'These types of model are from a plugin, and have names that the export can\'t use. None '
                             'of their settings are exported.',
    'private_settings': 'These types of model are from a plugin, and have settings that hold a file path or a user name. '
                        'Those values are not exported. "(left out: private)" stands in their place.',
    'unlisted_settings': 'These time series or functions are used by a plugin\'s runoff or routing models, on settings '
                         'that the export doesn\'t include. They are not exported.',
    'runoff_at_link_start': 'The project adds the runoff from each catchment at the start of its link, not at the end. The '
                            'export can\'t state that for the routing of these links, so the flows in them and '
                            'downstream may differ from Source.',
    'constituent_attachments': 'These time series or functions are used by constituent models. They are not exported.',
    'possible_leftovers': 'These time series or functions are on models that aren\'t in the network. They are probably '
                          'left over from models that have been replaced, but a plugin model that the export doesn\'t '
                          'recognise might use them. They are not exported.',
    'leftovers': 'These time series or functions are left over from models that have been replaced. They don\'t affect '
                 'the simulation, and are not exported.',
    'gauge_observations': 'These gauges have observed flow. It doesn\'t affect the simulation, and is not exported.',
    'ignored_input_set_data': 'These data sources have data for an input set that Source ignores in a run. The export, '
                              'like a run, uses only the data for the topmost input set that the current one inherits '
                              'from.',
    'matched_by_position': 'These data sources were reloaded from their files, as a run does. Source matched their series '
                           'by position, and some have a different name in the file from before. If the columns of a file '
                           'may have changed, check that the series are the right ones.',
    'not_a_single_run': 'The project is set to run as this analysis, not as a single run. The export describes the model, '
                        'with the period set for the analysis, but not how the analysis runs it.',
}

# The names of types that can be part of a file's name. Whatever reads the export must know the same
# ones, as it expects tables for these
_FILE_NAME = re.compile('[A-Za-z0-9_.+-]{1,150}')
# Those that a script can import, to ask about the type. One nested in another, Outer+Inner, isn't
_IMPORTABLE_NAME = re.compile('[A-Za-z_][A-Za-z0-9_]*([.][A-Za-z_][A-Za-z0-9_]*)*')

# What stands in the tables for a value of a plugin's setting that is a file path or holds a user name
PRIVATE_VALUE = '(left out: private)'

# Routing, of the kinds whose tables can't state where runoff enters, that can add it at the end of the
# link instead. Any other, eg Muskingum, loses runoff added there
LAGS = ['RiverSystem.Flow.LaggedFlowRoutingWrapper', 'RiverSystem.Flow.LaurensonLagWrapper']


class BundleError(RuntimeError):
    '''
    The project can't be exported completely. str() gives the whole message, in one piece. To show
    the problems one by one, use:

    problems: a list of the problems, each as it reads in the message. Empty if the error has only
    one message. Don't split the message to get them: names in it can contain a semicolon.

    summary: what the message says besides the problems: the sentence before them and any advice
    that follows them. The whole message if there is no list.
    '''
    def __init__(self, *args, problems=(), advice=''):
        '''With problems, the one other argument is the sentence before them. advice follows them.'''
        self.problems = list(problems)
        if self.problems:
            sentence, = args
            advice = advice and '. ' + advice
            self.summary = sentence + advice
            args = ('%s: %s%s' % (sentence, '; '.join(self.problems), advice),)
        super().__init__(*args)
        if not self.problems:
            self.summary = str(self)


# A path on Windows in quotes, as Source and .NET give most of them
_QUOTED_PATH = re.compile(r"""(?<!\w)(['"])((?:[A-Za-z]:[\\/]|\\\\)[^"\r\n]*?)\1(?!\w)""")
# The folders of any other, with each \ perhaps doubled. Text after the path can have a / in it, as in
# m3/day, so a / after the name of a file is part of the path only if the path then ends in another file
_FOLDERS = re.compile(
    r"""(?: (?<![^\W_])[A-Za-z]:(?: \\[\\/]* | /+(?=[^\\/:*?"<>|\r\n]*[\\/.]) ) | (?<![\\:\w])\\\\+ )
        (?: [^\\/:*?"<>|\r\n]*[^\\/:*?"<>|\r\n\s]\\+
          | (?! [^\\/:*?"<>|\r\n]*\.[A-Za-z]\w*(?: [.,;)'"]+\s
                | \s(?! [^\\/:*?"<>|\r\n]*/ (?:[^\\/:*?"<>|\r\n]*[\\/])* [^\\/:*?"<>|\r\n\s]+\.[A-Za-z])))
            [^\\/:*?"<>|\r\n]+/+ )*""", re.VERBOSE)
_STACK_TRACE = re.compile(r'\s+at \S|\s*(?:File ".*", line \d|Traceback \(|(?:Server|Python) stack trace:)')


def _reason(error):
    '''
    What an error says, for the user: without a stack trace, or the folder of any file it names.
    Log the error itself at debug level.
    '''
    fault = getattr(error, 'fault', None) or (error.args[0] if error.args else None)
    if isinstance(fault, dict):                 # as Veneer reports an error in Source
        log = [str(line) for line in fault.get('Log') or []][-10:]          # of a failed run
        messages = []
        while isinstance(fault, dict):
            messages.append(fault.get('Message') or fault.get('ExceptionType'))
            fault = fault.get('InnerException')
        text = ': '.join(_without_repeats(m for m in messages if m)) or 'Source gave no reason'
        text += ' (%s)' % '; '.join(log) if log else ''
    else:
        text = str(error)
    lines = [line for line in text.splitlines() if not _STACK_TRACE.match(line)]
    text = _QUOTED_PATH.sub(lambda m: m.group(1) + ntpath.basename(m.group(2).rstrip('\\/')) + m.group(1), '\n'.join(lines))
    return _FOLDERS.sub('', text)


def _query(name, fn, *args, **kwargs):
    '''Call fn, reporting any failure as a BundleError naming the query.'''
    try:
        return fn(*args, **kwargs)
    except BundleError:
        raise
    except Exception as e:
        logger.debug('%s failed', name, exc_info=True)
        raise BundleError('%s failed: %s' % (name, _reason(e))) from e


def _without_repeats(values):
    return list(dict.fromkeys(values))


def _model_changed():
    return BundleError('The model was changed in Source during the export. Export it again')


def _checked(source, names, identities, models, members, left_out=(), check_unchanged=lambda: None):
    '''
    A copy of source whose property queries must return a value for each model that has the property,
    and for no other. It doesn't ask for names and models again, so that all tables have the ones given.

    Source skips an element whose value can't be read, and veneer-py pairs the values left with models
    by position. So each value is asked for together with the identity of its element.

    names, identities, models: of each element, in the same order. The models are the types.
    members: model type -> names of its members.
    left_out: model types that the copy treats as no model, so that nothing is asked about them.
    check_unchanged: raises an error if someone has changed the model since, which explains a wrong answer.
    '''
    known = set(name for names in members.values() for name in names)

    def checked(kind):
        def get(parameter, *args, **kwargs):
            answers = source.values_by_element(parameter, kind, *args, **kwargs)
            if [identity for identity, _, _ in answers] != identities:
                raise _model_changed()
            member = parameter.split('.')[0]
            if member in known:
                has = [m is not None and member in members[m] for m in models]
                found = [is_found for _, is_found, _ in answers]
                if found != has:
                    check_unchanged()
                    wrong = [i for i, (a, b) in enumerate(zip(found, has)) if a != b][0]
                    raise BundleError('%s of %s: Source returned %d values for %d models, and %s for %s' % (
                        parameter, ', '.join(_without_repeats(m for m, h in zip(models, has) if h)), sum(found), sum(has),
                        'none' if has[wrong] else 'one', ' / '.join(map(str, names[wrong]))
                        + ('' if has[wrong] else ', whose model isn\'t known to have it')))
            return [value for (_, is_found, value), m in zip(answers, models) if is_found and m not in left_out]
        return get

    result = copy.copy(source)
    for name, kind in (('get_param_values', 'value'), ('get_data_sources', 'data source'), ('get_functions', 'function')):
        setattr(result, name, checked(kind))
    # A link's name is reached through its routing, so it would be taken for a setting of that
    result.enumerate_names = lambda **kwargs: list(names)
    result.get_models = lambda **kwargs: [None if m in left_out else m for m in models]
    return result


class BundleExtractor(SourceExtractor):
    def __init__(self, v, dest, allow_changes_in_memory=False, private=(), **kwargs):
        '''private: patterns for text that can't be exported, which the warnings leave out of names.'''
        super().__init__(v, dest, **kwargs)
        self.allow_changes_in_memory = allow_changes_in_memory
        self.private = private

    def extract_source_config(self):
        self.current_dest = self.dest
        self._ensure()
        self.warnings = []
        self.warning_counts = {}        # code -> how many names it is about
        self.model_types = {}
        # Types of plugins' models: without tables, and with a private value replaced
        self.without_settings = []
        self.with_private_values = []

        self.progress('Getting the network')
        self.network = _query('network', self.v.retrieve_json, '/network')
        self._check_has_model()

        self.progress('Getting data sources')
        self.data_sources = _query('data_sources', self.v.data_sources)
        self.input_set = self._current_input_set()
        self._check_start_changes()
        self._get_model_facts()
        self._check_unstated()
        self._find_used_items()

        self._extract_run_configuration()
        self._extract_structure()
        runoff = self._extract_runoff_configuration()
        self._extract_generation_configuration()
        links = self._extract_routing_configuration()
        self._warn_of_constituent_models()
        self._warn_of_settings()
        self._check_uses({'runoff': runoff, 'routing': links, 'link': links})
        # Only now are the exported series known. The tables above hold their names, not their values
        paths = set(runoff['time series'].values())
        self._warn_of_ignored_data(paths)
        self._reload_data_sources(paths)
        self._extract_input_series(paths)
        # Last, as it holds the warnings
        self._shorten_warnings()
        self.write_json('run_config', dict(self.run_config, warnings=self.warnings))

    def _add_warning(self, code, items):
        '''Add a warning to the export, about the items with these names. Too long a list is left empty.'''
        if code == NEVER_SHORTENED:
            found = _without_repeats(items)
            if len(found) > MAX_WARNING_NAMES or any(len(name) > MAX_WARNING_TEXT for name in found):
                raise self._cannot_list_types()

        def public(name):
            for text in (name, ntpath.basename(name)):
                if not _has_private_text(text, self.private):
                    return text
            return '(a name with a file path in it)'

        def cut(name, end=''):
            room = MAX_WARNING_TEXT - len(end)
            return (name if len(name) <= room else name[:room - 3] + '...') + end
        # Different names can become the same one
        names = Counter(cut(public(name)) for name in _without_repeats(items))
        self.warning_counts[code] = sum(names.values())
        self.warnings.append({'code': code, 'message': WARNINGS[code], 'items': [
            name if count == 1 else cut(name, ' (%d of this name)' % count) for name, count in names.items()]})
        if len(names) > MAX_WARNING_NAMES:
            self._empty_warning(self.warnings[-1])

    def _cannot_list_types(self):
        return BundleError('The project has types of plugin model with names that the export can\'t use. They must be '
                           'listed in full, but there are too many of them, or their names are too long')

    def _empty_warning(self, warning):
        '''Leave out the names, and say how many there are.'''
        warning['items'] = []
        warning['message'] += ' There are %d of them, too many to list.' % self.warning_counts[warning['code']]

    def _shorten_warnings(self):
        '''
        Leave out the longest lists of names until run_config.json keeps to its limit. Refuse the
        project if it can't, because of the one list that is never left out.
        '''
        def size(value):
            return len(json.dumps(value))           # which is all ASCII, as in the file
        total = size(dict(self.run_config, warnings=self.warnings))
        while total > MAX_RUN_CONFIG_BYTES:
            lists = [w for w in self.warnings if w['items'] and w['code'] != NEVER_SHORTENED]
            if not lists:
                raise self._cannot_list_types()
            longest = max(lists, key=lambda w: size(w['items']))
            before = size(longest)
            self._empty_warning(longest)
            total += size(longest) - before

    def write_json(self, fn, data):
        # Closed here, so that a failure to write it isn't lost
        with self.writeable(fn + '.json') as f:
            json.dump(data, f)

    def write_csv(self, fn, df):
        # Without the time in the compressed file, so an unchanged project gives the same files
        self._ensure()
        df.to_csv(os.path.join(self.current_dest, fn + '.csv.gz'), compression={'method': 'gzip', 'mtime': 0})

    def _check_has_model(self):
        '''Refuse a scenario without subcatchments, as only catchment models can be imported.'''
        features = self.network['features']
        if any(f['properties'].get('feature_type') == 'catchment' for f in features):
            return
        raise BundleError('The open scenario, %s, has no %s. If the model is in another scenario, choose that one' % (
            _query('scenario.Name', self.v.model.get, 'scenario.Name'),
            'catchment model to export: it has nodes or links, but no subcatchments' if features
            else 'model to export: it is empty'))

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

    def _check_start_changes(self):
        '''Refuse a project whose values Source changes when a run starts, saying how.'''
        model = self.v.model
        script = model._init_script() + START_CHANGES_SCRIPT % _unicode_literal(self.input_set)
        response = _query('changes made when a run starts', model._safe_run, script)['Response']

        problems = []
        # The names for each warning, by its code
        plugins = {'unrecognised_plugins': [], 'plugins_on_links': [], 'plugins_on_catchments': [],
                   'plugin_types_on_elements': []}
        elements = {}
        # The last of each is the type of model for one on an element, or the plugin of a plugin's
        for kind, name, count in model.simplify_response(response) or []:
            if kind == 'plugin':
                plugins['unrecognised_plugins'].append('%s (%s)' % (name, count))
                continue
            if kind in ('plugin on link', 'plugin on catchment'):
                plugins['plugins_on_links' if kind == 'plugin on link' else 'plugins_on_catchments'].append(name)
                plugins['plugin_types_on_elements'].append(count)
                continue
            if kind in ('catchment', 'link', 'groundwater', 'plugin groundwater'):
                elements.setdefault((kind, count), []).append(name)
                continue
            changes = '%d change%s' % (count, '' if count == 1 else 's')
            where = 'input set %s' % name
            if name != self.input_set:
                where += ', which %s inherits from,' % self.input_set
            other_set = 'Choose another input set in Source, or '
            save = ' and save the project under a new name'
            problems.append({
                'typed': '%s has %s typed in it. %sapply the changes to the model, clear them from the input set%s' % (
                    where, changes, other_set, save),
                'file': '%s has %s read from a file. %sapply the changes to the model, remove the file from the '
                        'input set%s' % (where, changes, other_set, save),
                'missing': '%s reads changes from a file, and the file can\'t be found. %sremove the file from the '
                           'input set if its changes aren\'t needed%s' % (where, other_set, save),
                'unreadable': 'in %s, the changes can\'t be read. %sclear them from the input set if they aren\'t '
                              'needed%s' % (where, other_set, save),
                'snapshot': 'the run is set to start from a snapshot (a saved state). Turn that off in Source',
                'operations': 'the scenario is set up for river operations, which can replace inputs. Turn that '
                              'off in Source',
            }[kind])
        for (kind, model_type), names in elements.items():
            names = _without_repeats(names)
            groundwater = ('link%s %s ha%s a groundwater model (%s), which moves water between the link and the '
                           'groundwater and so changes the flow in the link')
            # Whose the model is, so that a plugin's that was taken for Source's own can be noticed
            whose = 'from a plugin' if kind == 'plugin groundwater' else 'part of Source itself'
            problems.append({
                'catchment': 'catchment%s %s ha%s a catchment model (%s), which runs in every time step and can '
                             'change the flow from the catchment',
                'link': 'link%s %s ha%s a model (%s) that can change the link during a run',
                'groundwater': groundwater,
                'plugin groundwater': groundwater,
            }[kind] % ('s' if len(names) > 1 else '', ', '.join(names), 've' if len(names) > 1 else 's',
                       '%s, %s' % (model_type, whose))
                + '. The export can\'t include it. If the model isn\'t needed, remove it and save the project under a '
                  'new name')
        if problems:
            raise BundleError('Source would change the model when a run starts, so the exported values might not be '
                              'the ones a run uses', problems=problems)
        for code, names in plugins.items():
            if names:
                self._add_warning(code, names)
                logger.warning('%s They are: %s', WARNINGS[code], ', '.join(_without_repeats(names)))

    def _check_unstated(self):
        '''Refuse a project with settings that change the flow in a run and that no table states.'''
        model = self.v.model
        script = model._init_script() + UNSTATED_SCRIPT % (
            _unicode_literal(self.input_set), '[%s]' % ', '.join(
                '[%s, %s]' % (_unicode_literal(m), self._has_tables(m))
                for m in self.model_facts['own'] if self._is_plugins(m)))
        response = _query('settings that change the flow', model._safe_run, script)['Response']
        found = {}
        for kind, name in model.simplify_response(response) or []:
            found.setdefault(kind, []).append(name)
        if found:
            raise BundleError(
                'The project has settings that the export can\'t include, and that change the flow in a run or prevent one',
                problems=['%s: %s' % (UNSTATED[kind], ', '.join(names)) for kind, names in found.items()],
                advice='If the model can do without them, change them in Source and save the project under a new name')

    def _get_model_facts(self):
        '''
        Ask Source what the tables don't say of the models, and refuse a project with a constituent
        filter that changes the flow. Sets model_facts, to a dict of
          own: type of model -> whether it is part of Source itself, not of a plugin
          filters: [type, whether it is Source's own, place, whether it changes the flow] of each filter
        and plugin_members, to a dict of type of a plugin's model -> names of its members.
        '''
        model = self.v.model
        response = _query('asking Source about constituent filters', model._safe_run,
                          model._init_script() + MODEL_FACTS_SCRIPT)['Response']
        facts = model.simplify_response(response)
        own = {}
        for model_type, is_own in facts['types']:
            # Two assemblies can each have a type of one name
            own[model_type] = is_own and own.get(model_type, True)
        if facts.get('unread'):
            self._add_warning('in_stream_models_unread', facts['unread'])
            logger.warning('%s They are: %s', WARNINGS['in_stream_models_unread'], ', '.join(facts['unread']))
        self.model_facts = {'own': own, 'filters': facts['filters']}
        # Of plugins' types only
        self.plugin_members = {}
        for model_type, names in facts.get('members') or []:
            self.plugin_members.setdefault(model_type, set()).update(names)

        places = {}
        for model_type, is_own, place, changes_flow in facts['filters']:
            if changes_flow:
                places.setdefault((model_type, is_own), []).append(place)
        def first_of(names):
            names = _without_repeats(names)
            more = len(names) - 3
            return ', '.join(names[:3]) + (' and %d other place%s' % (more, '' if more == 1 else 's') if more > 0 else '')

        if places:
            raise BundleError(
                'The project has constituent filters that can change the flow, which the export can\'t include',
                problems=['a filter (%s, %s) on %s' % (
                    model_type, 'part of Source itself' if is_own else 'from a plugin', first_of(names))
                    for (model_type, is_own), names in places.items()],
                advice='If the model can do without them, remove them in Source and save the project under a new name')

    def _warn_of_constituent_models(self):
        '''Name the types of filter, and of plugins' constituent models. Call once the tables are written.'''
        flow_models = self.model_types['catchment.runoff'] + self.model_types['link.routing']
        filters = self.model_facts['filters']
        for code, types in (
                ('constituent_filters', [f[0] for f in filters]),
                ('plugin_constituent_models',
                 [m for m, is_own in self.model_facts['own'].items() if not is_own and m not in flow_models]
                 + [f[0] for f in filters if not f[1]])):
            if types:
                self._add_warning(code, types)
                logger.warning('%s They are: %s', WARNINGS[code], ', '.join(_without_repeats(types)))

    def _is_plugins(self, model_type):
        '''Whether a type of model is a plugin's. Not if Source didn't say, so that it is treated as Source's own.'''
        return self.model_facts['own'].get(model_type) is False

    def _has_tables(self, model_type):
        '''
        Whether the export has tables of the settings of models of this type. Its name must fit in a
        file's name, and for a plugin's be one that Source can be asked about.
        '''
        return bool(_FILE_NAME.fullmatch(model_type)) and (
            not self._is_plugins(model_type) or bool(_IMPORTABLE_NAME.fullmatch(model_type)))

    def _warn_of_settings(self):
        '''Name the plugins' models whose settings were left out. Call once the tables are written.'''
        for code, types in (('settings_not_exported', self.without_settings), ('private_settings', self.with_private_values)):
            if types:
                self._add_warning(code, types)
                logger.warning('%s They are: %s', WARNINGS[code], ', '.join(_without_repeats(types)))

    def _sources_of(self, paths):
        '''The positions of the data sources of the series at these paths.'''
        ids = {DATA_SOURCE_PREFIX + self._split_path(path)[0] for path in paths}
        return [position for position, source in enumerate(self.data_sources) if source['id'] in ids]

    def _warn_of_ignored_data(self, paths):
        names = []
        for position in self._sources_of(paths):
            ignored = self.ignored_sets[position]
            if ignored and self.used_items[position] >= 0:
                names.append(self.data_sources[position]['Name'])
                logger.warning('Data source %s has data for input set%s %s, which Source ignores in a run. The export, '
                               'like a run, uses the data for %s, the topmost input set that %s inherits from',
                               self.data_sources[position]['Name'], 's' if len(ignored) > 1 else '',
                               ', '.join(ignored), self.top_input_set, self.input_set)
        if names:
            self._add_warning('ignored_input_set_data', names)

    def _reload_data_sources(self, paths):
        '''
        Give the data sources of the series at these paths the values a run would, by reloading
        those that Source reloads when a run starts. Refuse if changes in memory aren't allowed.
        '''
        # Veneer's ReloadOnRun also counts series, and kinds of source, that a run doesn't reload
        reloading = [(position, self.data_sources[position]['Name']) for position in self._sources_of(paths)
                     if self.reloaded_for_run[position]]
        if not reloading:
            return
        if not self.allow_changes_in_memory:
            raise BundleError(
                'Source reloads these data sources from their files when a run starts, so the exported values might '
                'not be the ones a run uses: %s. Reload it in Source and turn off Reload on Run for it, or save the '
                'project, close Source and export the project file instead. Saving keeps your own changes: the export '
                'hasn\'t made any' % ', '.join(name for _, name in reloading))
        by_position = [name for position, name in reloading if self._reload_data_source(position, name)]
        if by_position:
            self._add_warning('matched_by_position', by_position)
        # What Veneer said of them, such as their periods, may have changed
        self.data_sources = _query('data_sources', self.v.data_sources)
        self._find_used_items()

    def _reload_data_source(self, position, name):
        '''Returns whether Source matched its series, by position, to some of another name.'''
        model = self.v.model
        script = model._init_script() + RELOAD_SCRIPT % (_unicode_literal(self.input_set), position)
        response = _query('Reloading data source %s' % name, model._safe_run, script)['Response']
        outcome, renamed = model.simplify_response(response) or ['nothing', 0]
        if outcome == 'unchanged':
            return False
        if outcome != 'reloaded':
            raise BundleError('Data source %s is set to reload when a run starts, but %s' % (name, {
                'missing': 'its file can\'t be found. Put the file back where the project expects it',
                'unreadable': 'its file can\'t be read, or no longer has the same series',
                'period': 'its file doesn\'t cover the period of the run',
                'other': 'its series are not from a file, which the export can\'t follow',
            }.get(outcome, 'Source gave an unexpected answer (%s)' % outcome)))
        if renamed:
            logger.warning('Reloaded data source %s from its file, as a run does. Source matched its series by position, '
                           'and %d of those in use have a different name in the file from before. If the columns of the '
                           'file may have changed, check that these are the right ones', name, renamed)
        else:
            logger.info('Reloaded data source %s from its file, as a run does', name)
        return bool(renamed)

    def _find_used_items(self):
        '''
        Ask Source what a run takes from each data source. Sets top_input_set, whose data are used,
        and lists with a value for each data source: used_items (the position of the item used, or
        -1), ignored_sets (names of input sets whose data are ignored) and reloaded_for_run.
        '''
        model = self.v.model
        script = model._init_script() + USED_ITEMS_SCRIPT % _unicode_literal(self.input_set)
        self.top_input_set, rows = model.simplify_response(
            _query('items of data sources', model._safe_run, script)['Response'])
        if [row[0] for row in rows or []] != [source['Name'] for source in self.data_sources]:
            raise BundleError('Source and Veneer list different data sources')
        self.used_items, self.ignored_sets, self.reloaded_for_run = [[row[i] for row in rows or []] for i in (1, 2, 3)]

    def _extract_run_configuration(self):
        def get(expression):
            return _query(expression, self.v.model.get, expression)

        config = 'scenario.CurrentConfiguration.'
        as_date = '.ToString("yyyy-MM-dd", System.Globalization.CultureInfo.InvariantCulture)'
        self.analysis_type = get(config + 'GetType().FullName')
        if self.analysis_type != SINGLE_RUN:
            self.analysis_name = get(config + 'Name')
            self._add_warning('not_a_single_run', [self.analysis_name])
            logger.warning('The project is set to run as %s, not as a single run. The export describes the model, '
                           'with the period set for that analysis, but not how that analysis runs it.',
                           self.analysis_name)
        seconds = float(get(config + 'TimeStep.GetTimeSpan().TotalSeconds'))
        self.run_config = {
            'scenario': get('scenario.Name'),
            'analysis_type': self.analysis_type,
            'input_set': self.input_set,
            # Dates only, here and in _input_series, as only daily models can be imported. Hourly
            # support needs times in the bundle format.
            # Formatted by Source: str() of a date depends on the computer's locale, as does the calendar
            # that a format alone uses
            'start_date': get(config + 'StartDate' + as_date),
            'end_date': get(config + 'EndDate' + as_date),
            'time_step': get(config + 'TimeStep.Name'),
            'timestep_seconds': int(seconds) if seconds.is_integer() else seconds,
        }

    def _check_gauges(self):
        '''
        Returns the gauges that leave flow alone, as position -> name, and what is wrong with the rest.
        '''
        model = self.v.model
        script = model._init_script() + GAUGES_SCRIPT
        response = _query('gauges', model._safe_run, script)['Response']

        passive = {}
        problems = []
        for position, name, mode in model.simplify_response(response):
            if mode == 'False':
                passive[position] = name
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
        script = model._init_script() + OWNERS_SCRIPT + USES_SCRIPT % _unicode_literal(self.input_set)
        response = _query('uses of time series and functions', model._safe_run, script)['Response']

        passive_gauges, problems = self._check_gauges()
        covered = {}
        left_out = {'replaced': {}, 'unsure': {}, 'plugin': {}, 'constituent': {}}
        observed = []
        unlisted = []
        for what, kind, position, element, prop, name, is_used, identifier in model.simplify_response(response):
            if kind in exported:
                # Source can record one series twice on a property
                uses = covered.setdefault((what, kind, position, element, prop), {})
                uses[identifier] = (name, is_used and uses.get(identifier, (name, True))[1])
            elif kind in left_out:
                left_out[kind].setdefault((what, name, identifier), []).append('%s of %s' % (prop, element))
            elif (what, kind, prop) == ('time series', 'gauge', 'GaugingFlow') and position in passive_gauges:
                observed.append(passive_gauges[position])
                logger.warning('%s has observed flow (time series %s). It doesn\'t affect the simulation, '
                               'and the observations are not exported.', element, name)
            else:
                problems.append('%s of %s: %s %s is on something the export doesn\'t cover' % (
                    prop, element, what, name))

        if observed:
            self._add_warning('gauge_observations', observed)
        for kind, code, where in (
                # An object that isn't in the model can't affect a run
                ('replaced', 'leftovers', 'left over from models that have been replaced'),
                ('unsure', 'possible_leftovers', 'on models that aren\'t in the network, though a plugin model that the '
                                                 'export doesn\'t recognise might use them'),
                ('plugin', 'plugin_inputs', 'by a plugin model that the export doesn\'t recognise'),
                ('constituent', 'constituent_attachments', 'by constituent models')):
            for (what, name, _), uses in left_out[kind].items():
                logger.warning('%d use%s of %s %s %s; not exported (%s%s)',
                               len(uses), '' if len(uses) == 1 else 's', what, name, where, ', '.join(uses[:3]),
                               ', ...' if len(uses) > 3 else '')
            if left_out[kind]:
                self._add_warning(code, [name for _, name, _ in left_out[kind]])

        for (what, kind, position, element, prop), uses in covered.items():
            uses = list(uses.values())
            names = ', '.join(name for name, _ in uses)
            # The link's own properties are reached through its routing model
            column = 'link.' + prop if kind == 'link' else prop
            if (position, column) not in exported[kind][what]:
                # A link itself is Source's own, whatever its routing is
                listed = None if kind == 'link' else exported[kind]['plugins'].get(position)
                if listed and prop not in listed[what]:
                    unlisted += [name for name, _ in uses]
                    logger.warning('%s of %s: %s %s is on a setting of a plugin\'s model that the export doesn\'t '
                                   'include; not exported', prop, element, what, names)
                    continue
                if kind == 'link' and position in exported[kind]['plugins']:
                    problem = '%s %s is on the link itself, which the export can\'t include with its routing' % (what, names)
                else:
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
        if unlisted:
            self._add_warning('unlisted_settings', unlisted)

        if problems:
            raise BundleError('The project can\'t be exported completely (%d problem(s))' % len(problems),
                              problems=problems)

    def _extract_structure(self):
        catchments = self.v.model.catchment
        fus = _query('get_functional_unit_types', catchments.get_functional_unit_types)
        constituents = _query('get_constituents', self.v.model.get_constituents)

        self.write_json('constituents', constituents)
        self.write_json('fus', _without_repeats(fus))
        self.write_json('network', self.network)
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

    def _runoff_enters_at_start(self):
        '''
        Whether a run adds the runoff from a catchment at the start of its link. If it does, refuse a
        project that has links with lag routing, whose table can't say so, and warn of those with
        routing that isn't known.
        '''
        model = self.v.model
        response = _query('where runoff enters links', model._safe_run, model._init_script() + RUNOFF_ENTRY_SCRIPT)
        at_end, others = model.simplify_response(response['Response'])
        lagged = [(name, kind) for name, kind in others if kind in LAGS]
        if not at_end and lagged:
            message = ('The project is set to add the runoff from each catchment at the start of each link, not at its '
                       'end. The export doesn\'t support that for the routing of: %s' % ', '.join(
                           '%s (%s)' % (name, kind) for name, kind in lagged))
            # Other routing would lose the runoff
            if len(lagged) == len(others):
                message += ('. If it doesn\'t matter for your use, set the project to add the runoff at the end and save '
                            'it under a new name')
            raise BundleError(message)
        if not at_end and others:
            names = [name for name, _ in others]
            self._add_warning('runoff_at_link_start', names)
            logger.warning('%s They are: %s', WARNINGS['runoff_at_link_start'], ', '.join(_without_repeats(names)))
        return not at_end

    def _extract_routing_configuration(self):
        at_start = self._runoff_enters_at_start()

        def as_run(table):
            '''The values that the start of a run gives the links.'''
            if 'link.ReceiveCatchmentFluxAtTop' in table.columns:
                table = table.assign(**{'link.ReceiveCatchmentFluxAtTop': at_start})
            if {'InflowBias', 'RoutingPower', 'IsGeneric'} <= set(table.columns):
                # As StorageRouting.GetQlimit rounds them. It looks at the power only if it leaves the bias
                generic = table['IsGeneric'].astype(bool)
                no_bias = generic & (table['InflowBias'].abs() < 0.001)
                linear = generic & ~no_bias & ((table['RoutingPower'] - 1).abs() < 0.001)
                table = table.assign(InflowBias=table['InflowBias'].mask(no_bias, 0.0),
                                     RoutingPower=table['RoutingPower'].mask(linear, 1.0))
            return table

        routing = self._extract_models_and_parameters(
            'link.routing', 'routing_models', 'fr', attachments=True, as_run=as_run)
        self._extract_models_and_parameters('link.constituents', 'transportmodels', 'cr')
        return routing

    def _extract_models_and_parameters(self, path, model_fn, param_prefix, attachments=False, as_run=None, **kwargs):
        '''
        Write the table of models, and for each model type its parameter values and scalar
        input values and, with attachments, the time series and functions attached to it.

        as_run: a function that gives a table of parameters the values that the start of a run would.

        A plugin's model whose type has a name that can't be used gets no tables but the first. One of
        Source's own is refused.

        With attachments, returns the paths in the time series tables and the names in the function
        tables, each by the position of the element among all of them and the property's name. Also
        plugins: for the position of each plugin's model, the properties that each kind of table lists.
        '''
        self.progress('Getting %s' % path)
        source = self.v.model
        for p in path.split('.'):
            source = getattr(source, p)
        ids = source.name_columns

        def elements():
            '''The names, the identities and the model types of the elements.'''
            answers = _query('get_models', source.values_by_element, 'GetType().FullName', **kwargs)
            return ([tuple(n) for n in _query('enumerate_names', source.enumerate_names, **kwargs)],
                    [identity for identity, _, _ in answers], [model for _, _, model in answers])

        names, identities, models = elements()
        if len(names) != len(models):
            raise BundleError('%s: Source returned %d names for %d models' % (path, len(names), len(models)))
        self.write_csv(model_fn, pd.DataFrame(
            [n + (m,) for n, m in zip(names, models)], columns=ids + ['model']))

        types = self.model_types[path] = _without_repeats(m for m in models if m is not None)
        left_out = [m for m in types if not self._has_tables(m)]
        own = [m for m in left_out if not self._is_plugins(m)]
        if own:
            raise BundleError('%s: the export can\'t include the settings of models with these names: %s' % (
                path, ', '.join('%s, part of Source itself' % m for m in own)))
        self.without_settings += left_out
        types = [m for m in types if m not in left_out]
        find = self.v.model
        # Sorted because their order can change from run to run
        inputs = {m: sorted(_query('find_inputs', find.find_inputs, m)) for m in types}
        parameters = {m: sorted(_query('find_parameters', find.find_parameters, m)) for m in types}
        either = {m: _without_repeats(inputs[m] + parameters[m]) for m in types}
        members = {m: _query('find_properties', find.find_properties, m) for m in types}
        unknown = [m for m in left_out if m not in self.plugin_members]
        if unknown:
            raise BundleError('%s: Source didn\'t say what settings these models have, so the values of others can\'t be '
                              'told from theirs: %s' % (path, ', '.join(unknown)))
        members.update((m, self.plugin_members[m]) for m in left_out)
        def check_unchanged():
            '''In an open project, someone can change a model while the tables are written.'''
            if elements() != (names, identities, models):
                raise _model_changed()

        checked = _checked(source, names, identities, models, members, left_out, check_unchanged)

        def write(prefix, properties, name, tabulate, *args, **options):
            '''Write a table for each model type, with a row per element and a column per property.'''
            tables = _query(name, tabulate, *args, **dict(kwargs, **options))
            for m in types:
                table = tables[m]
                if prefix == param_prefix and as_run:
                    table = as_run(table)
                missing = [p for p in properties[m] if p not in table.columns]
                if missing:
                    raise BundleError('%s of %s: Source returned nothing for %s' % (
                        name, m, ', '.join(missing)))
                if len(table) != models.count(m):
                    raise BundleError('%s of %s: %d rows for %d models' % (
                        name, m, len(table), models.count(m)))
                if prefix in (param_prefix, param_prefix + 'i') and self._is_plugins(m):
                    table = self._without_private_values(m, table, properties[m])
                self.write_csv('%s-%s' % (prefix, m), table[ids + properties[m]])
            return tables

        write(param_prefix, parameters, 'tabulate_parameters', checked.tabulate_parameters)
        write(param_prefix + 'i', inputs, 'tabulate_input_values', checked.tabulate_input_values)
        if not attachments:
            check_unchanged()
            return None

        series = write(param_prefix + '-inputs', inputs, 'tabulate_inputs', checked.tabulate_inputs,
                       input_set=self.input_set)
        # tabulate_functions covers inputs only
        functions = write(param_prefix + '-functions', either, 'get_functions', checked._tabulate_properties,
                          lambda m: either[m], checked.get_functions)
        check_unchanged()

        def attached(tables, properties):
            return {(position, p): name for m in types for p in properties[m]
                    for position, name in zip([i for i, other in enumerate(models) if other == m], tables[m][p])
                    if name}
        return {'time series': attached(series, inputs), 'function': attached(functions, either), 'plugins': {
            position: {'time series': inputs.get(m, ()), 'function': either.get(m, ())}
            for position, m in enumerate(models) if self._is_plugins(m)}}

    def _without_private_values(self, model_type, table, properties):
        '''The table of a plugin's model, with any value that is a file path or holds a user name replaced.'''
        for p in properties:
            # Those with a . lead to the link, which is Source's own
            if '.' in p or table[p].dtype.kind in 'biuf':
                continue
            # Between commas, as it is in the file
            private = [_has_private_text(',%s,' % (value,), self.private) for value in table[p]]
            if any(private):
                table = table.assign(**{p: [PRIVATE_VALUE if hide else value for value, hide in zip(table[p], private)]})
                self.with_private_values.append(model_type)
        return table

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
        summary, input_set = self._series_summary(path, group, item)
        # data_source_item escapes none of these. Veneer decodes a url twice (once, without
        # double_escape_slashes) and then compares names, in which a / is written %2F, except
        # that a data source's folders are separated by / itself.
        double = self.v.double_escape_slashes
        group, item, input_set = [
            n.replace('%', '%2525' if double else '%25').replace('?', '%3F')
            for n in (group, item, _veneer_url_safe_id_string(input_set))]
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
        '''Veneer's summary of a series, and the name of an input set it gives that series for.'''
        if any(self.used_items[position] < 0 for position in self._sources_of([path])):
            inherited = '' if self.top_input_set == self.input_set else \
                ', the topmost one that %s inherits from and the only one whose data Source uses' % self.input_set
            raise BundleError('%s: data source %s has no data for input set %s%s' % (
                path, group, self.top_input_set, inherited))
        matches = [
            (detail['TimeSeries'], input_set)
            for source, used in zip(self.data_sources, self.used_items)
            if source['id'] == DATA_SOURCE_PREFIX + group and used >= 0
            for input_set in self._name_for_item(source['Items'], used)
            for detail in source['Items'][used]['Details'] if _veneer_url_safe_id_string(detail['Name']) == item]
        if len(matches) != 1:
            raise BundleError('%s: data source %s has %d series of that name in input set %s, not one' % (
                path, group, len(matches), self.input_set))
        return matches[0]

    def _name_for_item(self, items, used):
        '''
        A list of one input set that only the item in position used is for, or of none.

        Veneer finds an item by input set, taking the first it comes to.
        '''
        names = [[_veneer_url_safe_id_string(n) for n in i['InputSets']] for i in items]
        only = [n for n in items[used]['InputSets']
                if sum(_veneer_url_safe_id_string(n) in others for others in names) == 1]
        return [self.input_set] if self.input_set in only else only[:1]

    def check_results_possible(self):
        '''
        Refuse a project whose results can't be exported, before anything is changed or run. Returns
        the names of the links. Call after extract_source_config.
        '''
        if self.analysis_type != SINGLE_RUN:
            raise BundleError('Results can only be exported for a single run, but the project is set to run as %s' %
                              self.analysis_name)
        if self.run_config['timestep_seconds'] != 86400:
            raise BundleError('Results can only be exported for a daily model, but the time step is %s' %
                              self.run_config['time_step'])
        return self._result_links()

    def extract_flow_results(self):
        '''
        Run the model as the project is set to, and write the daily flow of each link.

        Call after extract_source_config, as a run changes the scalar inputs. Clears the runs held by
        Source, and changes what it records and saves.
        '''
        links = self.check_results_possible()
        recorder = next(r for group in self._get_recorder_batches() for r in group if r['label'] == FLOW_LABEL)

        model = self.v.model
        # A saved recorder set would replace the recorder set here
        _query('clear_recorder_sets', model.simulation.clear_recorder_sets)
        saving = model.simplify_response(_query(
            'Switching off saving of results', model._safe_run, model._init_script() + STOP_SAVING_SCRIPT)['Response'])
        if saving:
            raise BundleError('Source would still save files after the run (%s)' % ', '.join(saving))
        _query('drop_all_runs', self.v.drop_all_runs)
        _query('configure_recording', self.v.configure_recording, enable=[recorder['recorder']], disable=[{}])

        self.progress('Running the model')
        _query('Running the model', self.v.run_model)
        run = _query('retrieve_run', self.v.retrieve_run)
        if not run:
            raise BundleError('The run gave no results')
        if run.get('Status') != 'RunSuccess':
            raise BundleError('The run didn\'t report success: its status is %s' % (run.get('Status') or 'missing'))
        flows = self._link_flows(run, recorder['retriever'], links)

        self.current_dest = os.path.join(self.dest, 'results')
        self.write_csv(FLOW_LABEL, flows)
        self.write_json('units', {FLOW_LABEL: 'm3/day'})

    def _result_links(self):
        '''The names of the links, each of which must identify one link in Veneer's results.'''
        with open(os.path.join(self.dest, 'network.json')) as fp:
            features = [f['properties'] for f in json.load(fp)['features']]
        names = [f['name'] for f in features if f.get('feature_type') in ('link', 'node')]
        links = [f['name'] for f in features if f.get('feature_type') == 'link']
        as_written = Counter(_veneer_url_safe_id_string(n) for n in names)
        repeated = [n for n in links if as_written[_veneer_url_safe_id_string(n)] > 1]
        if repeated:
            raise BundleError('Results can\'t be told apart: another link or node has the same name as %s' %
                              ', '.join(_without_repeats(repeated)))
        if not links:
            raise BundleError('The project has no links to export results for')
        return links

    def _link_flows(self, run, criteria, links):
        wanted = set(links)
        found = [r for r in run['Results']
                 if r['NetworkElement'] in wanted and all(r[k] == value for k, value in criteria.items())]
        count = Counter(r['NetworkElement'] for r in found)
        wrong = [n for n in links if count[n] != 1]
        if wrong:
            raise BundleError('The run gave no single flow result for %s' % ', '.join(wrong))

        flows = _query('Getting results', self.v.retrieve_multiple_time_series, run_data=dict(run, Results=found),
                       criteria=criteria, name_fn=veneer.name_for_location)
        # Daily volumes, so per day
        units = set(flows.attrs['units'].values())
        if not units <= {'m\u00b3', 'm3', 'm^3'}:
            raise BundleError('The flow results are in %s, not m3' % ', '.join(map(str, units)))
        period = [self.run_config[k] for k in ('start_date', 'end_date')]
        if (not len(flows) or [d.strftime('%Y-%m-%d') for d in flows.index[[0, -1]]] != period
                or flows.isna().values.any()):
            raise BundleError('The results don\'t have a flow for every day from %s to %s' % tuple(period))
        flows = flows[links]
        flows.index.name = 'Date'
        return flows


# --- Private text
#
# Names in a project often come from files, so a path on someone's computer can appear in any
# exported file. Source and Veneer also turn paths into names (C:\Users\me\rain.csv becomes
# C_Users_me_rain_csv), so paths are looked for in that form too.

_SEPARATORS = r'[_\-.:\\/]+'
_START = r'(?<![^\W_])'             # not within a word
_END = r'(?![^\W_])'


def _words(text):
    '''A pattern for text with any punctuation or spaces between its words.'''
    return r'(?:[^\w\n,"]|_)*'.join(re.escape(w) for w in re.findall(r'[^\W_]+', text))


def _path_patterns(path):
    '''Patterns for a path, as written and made into a name.'''
    parts = [p for p in map(_words, re.split(r'[\\/]+', path)) if p]
    has_drive = bool(re.match(r'[A-Za-z]:', path))
    if len(parts) < 2:
        return []                     # only a drive, or one folder: too common to be a sign of a path
    name = _SEPARATORS.join(parts)
    if has_drive and len(parts) > 3:
        name = '(?:%s%s)?%s' % (parts[0], _SEPARATORS, _SEPARATORS.join(parts[1:]))
    return [_START + name + _END]


def _private_patterns(status):
    '''Patterns for text that says where, or by whom, the project was exported.'''
    patterns = [
        r'[A-Za-z]:\\', _START + r'[A-Za-z]:/(?!/)',                 # drives
        # Without the :, which Veneer leaves out of names
        _START + r'[A-Za-z]\\\w', _START + r'[A-Za-z]/(?:[^\n,"/]+/)+[^\n,"/]+\.[A-Za-z]\w{1,4}' + _END,
        r'\\\\[^\\\s]', r'file://', r'(?<![:\w/])//[\w.\-]+/\w',     # network paths
    ]
    # Anyone's folder, as written or made into a name
    user_folders = r'(?:users|documents[ _.\-]*and[ _.\-]*settings)'
    patterns.append(_START + r'[A-Za-z]' + _SEPARATORS + user_folders + _SEPARATORS + r'[^\W_]')
    patterns += _path_patterns(status.get('HostExe') or '')
    patterns += _path_patterns(ntpath.dirname(status.get('ProjectFullFilename') or ''))

    user = _words(status.get('User') or '')
    if user:
        # A login can also be a word or a place name, so it must look like part of a path.
        # What follows or precedes it within one: a space does, so Sam/x is found but not Sam Creek/x
        inside = r'''[^\\/\r\n\t,;"'()=\[\]]'''
        patterns += [
            r'(?<=[\\/])%s(?!%s)' % (user, inside),
            r'(?<!%s)%s(?=[\\/])' % (inside, user),
            # In a folder of users
            r'%s(?:users|home|documents[ _]and[ _]settings|profiles)%s%s%s' % (
                _START, _SEPARATORS, user, _END),
            # After a drive and a folder
            r'%s[A-Za-z]%s[^\W_](?:[^\n,"]*[^\W_])?%s%s(?:(?=[_\-.])|(?!%s))' % (
                _START, _SEPARATORS, _SEPARATORS, user, inside),
            # Straight after a drive, with more of the path after it
            r'%s[A-Za-z]%s%s(?=[_\-.:\\/])' % (_START, _SEPARATORS, user),
        ]
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def _strings(value):
    '''Every string in a parsed json value.'''
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            for s in _strings(v):
                yield s
    elif isinstance(value, list):
        for v in value:
            for s in _strings(v):
                yield s


def _has_private_text(text, patterns):
    return any(pattern.search(t) for t in (text, unquote(text)) for pattern in patterns)


def _check_private_text(name, content, patterns):
    '''Raise BundleError if an exported file holds a path or a user name.'''
    if name.endswith('.gz'):
        content = gzip.decompress(content)
    text = content.decode('utf-8')
    if name.endswith('.json'):
        text = '\n'.join(_strings(json.loads(text)))        # without json's escapes
    texts = [text, unquote(text)] if '%' in text else [text]
    for text in texts:
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                # The whole name or value it is in
                start = max(text.rfind(c, 0, match.start()) for c in '\n,"') + 1
                ends = [e for e in (text.find(c, match.end()) for c in '\n,"') if e >= 0]
                found = text[start:min(ends + [len(text)])].strip()
                fix = 'Give the model another name' if name == MANIFEST else \
                    'Rename the data source (or other item) of that name in Source'
                raise BundleError('%s would include private text, a file path or user name: %s. %s, then export again' % (
                    name, found[:300], fix))


# --- The bundle


def _sha256(contents):
    digest = hashlib.sha256()
    for name in sorted(contents):
        digest.update(name.encode('utf-8') + b'\0')
    for name in sorted(contents):
        digest.update(contents[name].read_bytes())
    return digest.hexdigest()


def _checked_contents(folder, model_name, status, patterns):
    '''The files in the folder, by name in the bundle, and the manifest. Refuses private text in any of them.'''
    contents = {p.relative_to(folder).as_posix(): p for p in Path(folder).rglob('*') if p.is_file()}
    manifest = json.dumps({
        'schema_version': BUNDLE_SCHEMA_VERSION,
        'model_name': model_name,
        'source_version': str(status['SourceVersion']),
        'veneer_version': str(status.get('Version', 'unknown')),
        'extractor_version': 'veneer-py ' + veneer.__version__,
        'exported_at': datetime.now(timezone.utc).isoformat(),
        'sha256': _sha256(contents),
        'files': sorted(contents),
    }, indent=2)

    _check_private_text(MANIFEST, manifest.encode('utf-8'), patterns)
    for name in sorted(contents):
        _check_private_text(name, contents[name].read_bytes(), patterns)
    return contents, manifest


def _delete(paths):
    '''
    Delete files and folders the export made, or warn of those it can't. Another program, such as a
    virus scanner, can hold a file open. That mustn't hide how the export ended, so it raises nothing.
    '''
    for wait in (0, 0.2, 0.5):
        time.sleep(wait)
        for path in paths:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)      # carries on past a file it can't delete
            else:
                try:
                    os.unlink(path)
                except OSError:
                    pass
        paths = [p for p in paths if os.path.lexists(p)]
        if not paths:
            return
    logger.warning('Could not delete %s. Another program may have a file open. What is left can hold data from the '
                   'project, so delete it yourself', ' or '.join(paths))


def _check_out(out, project):
    '''Refuse to write over the project, or over any file that isn't a zip. project: its path, if known.'''
    if project and _is_same_file(out, project):
        raise BundleError('%s is the project being exported. Give the zip file another name' % out.name)
    if not os.path.lexists(str(out)):
        return
    if '.rsproj' in (out.suffix.lower(), Path(os.path.realpath(str(out))).suffix.lower()):
        raise BundleError('%s is a Source project, so it won\'t be replaced. Give the zip file another name' % out.name)
    if not _is_ordinary_zip(out):
        raise BundleError('%s exists and isn\'t a zip file (or is a Source project, or can\'t be read), so it won\'t be '
                          'replaced. Give the zip file another name' % out.name)


def _is_same_file(a, b):
    try:
        return os.path.samefile(str(a), str(b))
    except OSError:         # one of them doesn't exist, or can't be reached
        return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b)))


def _is_ordinary_zip(path):
    '''Whether this is a zip file, but not a Source project, which is one too.'''
    if not zipfile.is_zipfile(str(path)):
        return False
    try:
        read_project(path)
        return False
    except NotAProject:
        return True


@contextmanager
def _temporary_files():
    '''Say so if the drive for temporary files is full.'''
    try:
        yield
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        logger.debug('No space for temporary files', exc_info=True)
        drive = os.path.splitdrive(tempfile.gettempdir())[0]
        # Without the cause, which would look like a failure to write the zip
        raise BundleError('There isn\'t enough free space for the export\'s temporary files%s. Free some space, then '
                          'export again' % (' on drive %s' % drive if drive else '')) from None


def write_bundle(v, out_path, model_name, with_results=False, allow_changes_in_memory=False):
    '''
    Export the project open in Source, through the Veneer client v, to a zip file.

    Without the options below, nothing is changed in the open project.

    with_results adds the daily flow of each link. That runs the model, clears the runs held by
    Source and changes what it records and saves, so use it on a project opened for the purpose.

    allow_changes_in_memory permits giving the open project the values a run would use: a data
    source set to reload when a run starts is reloaded from its file. Without it, such a project is
    refused. Use it only on a project opened for the purpose and closed without saving, never on one
    someone is working on. Nothing is saved to the project file either way.

    Raises BundleError, leaving any existing file at out_path as it was, if the project can't be
    exported completely or the export would include file paths or a user name. Its summary and
    problems give the reasons one by one. An existing file is replaced only if it is a zip, and not
    a Source project.

    What the user should know about a finished export is logged, and is in the warnings of its
    run_config.json: a list of {'code', 'message', 'items'}, where the items are names. WARNINGS has
    the codes.
    '''
    return _write_bundle(v, out_path, model_name, with_results, allow_changes_in_memory)[0]


def _write_bundle(v, out_path, model_name, with_results, allow_changes_in_memory):
    '''As write_bundle. Returns the path and the name of the scenario.'''
    out = Path(out_path)
    # Its own name, as another export may be writing to the same place. No longer than with .part added
    part = out.with_name('%s.%s.part' % (out.name[:-9], uuid.uuid4().hex[:8]))
    status = _query('status', v.status)
    if not isinstance(status, dict) or not status.get('SourceVersion'):
        raise BundleError('Veneer didn\'t report the version of Source')
    _check_out(out, status.get('ProjectFullFilename'))
    patterns = _private_patterns(status)

    made = []
    try:
        with _temporary_files():
            temporary = tempfile.mkdtemp(prefix='veneer-bundle-')
            made.append(temporary)
            folder = os.path.join(temporary, 'bundle')
            extractor = BundleExtractor(v, folder, allow_changes_in_memory=allow_changes_in_memory, private=patterns)
            extractor.extract_source_config()
            if with_results:
                extractor.check_results_possible()
            contents, manifest = _checked_contents(folder, model_name, status, patterns)

            if with_results:
                extractor.extract_flow_results()
                contents, manifest = _checked_contents(folder, model_name, status, patterns)

        try:
            with zipfile.ZipFile(str(part), 'x', zipfile.ZIP_DEFLATED) as z:
                made.append(str(part))
                z.writestr(MANIFEST, manifest)
                for name in sorted(contents):
                    z.write(str(contents[name]), name)
            os.replace(str(part), str(out))
        except OSError as e:
            logger.debug('Could not write the zip', exc_info=True)
            raise BundleError('Could not write %s: %s' % (out.name, e.strerror or _reason(e))) from e
    finally:
        _delete(made)
    return out, extractor.run_config['scenario']


def _arg_parser():
    parser = argparse.ArgumentParser(
        prog='python -m veneer.bundle', description='Export a Source project as a zip file for import into Ockwa.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--port', type=int, help='Port of a running Veneer, with the project open and scripts allowed')
    source.add_argument('--project', help='Source project file to open')
    parser.add_argument('--scenario', metavar='NAME', help='Scenario to export, needed if --project has several')
    parser.add_argument('--veneer-exe', help='Veneer command line program to open --project with')
    parser.add_argument('--out', required=True, help='Zip file to write')
    parser.add_argument('--model-name', help='Name for the model (default: the project file\'s name)')
    parser.add_argument('--with-results', action='store_true',
                        help='Also run the model and include the daily flow of each link (with --project only)')
    return parser


def _export(v, args):
    '''Returns the zip file's path and the name of the scenario.'''
    try:
        status = v.status()
    except requests.exceptions.ConnectionError as e:
        raise BundleError('Could not connect to Veneer on port %d. Is it running?' % args.port) from e
    name = args.model_name or ntpath.splitext(ntpath.basename(
        status.get('ProjectFullFilename') or status.get('ProjectFile') or ''))[0]
    if not name:
        raise BundleError('The project has no file name to name the model by. Use --model-name')
    # A project opened by this command is closed without saving. One on a port is the user's
    return _write_bundle(v, args.out, name, args.with_results, allow_changes_in_memory=args.project is not None)


def _several_scenarios(names, advice):
    return BundleError('The project has %d scenarios' % len(names), problems=[n or '(no name)' for n in names],
                       advice=advice)


def _scenario_to_open(args):
    '''The scenario to ask VeneerCmd for, or None for the only one. Never chooses one of several.'''
    try:
        names = read_project(args.project).scenarios
    except NotAProject as e:
        raise BundleError(_reason(e)) from e
    if args.scenario is None:
        if len(names) > 1:
            raise _several_scenarios(names, 'Choose one with --scenario NAME')
        return None
    if not names:
        raise BundleError('The names of the project\'s scenarios can\'t be read, so %s can\'t be chosen. Open it in '
                          'Source and use --port' % args.scenario)
    try:
        return scenario_argument(args.scenario, names)
    except UnknownScenario as e:
        raise BundleError('%s. Its scenarios are' % e, problems=[n or '(no name)' for n in names],
                          advice='If two have the same name, open the one to export in Source and use --port'
                          if args.scenario in names else 'Choose one with --scenario NAME') from e


def _check_scenario(v, wanted):
    '''Refuse to go on with a scenario that Source chose and the user didn\'t.'''
    if wanted is not None:
        opened = _query('scenario.Name', v.model.get, 'scenario.Name')
        if opened != wanted:
            raise BundleError('Source opened the scenario %s, not %s' % (opened, wanted))
        return
    # The names in the project file can be missing
    names = v.model.simplify_response(_query(
        'scenarios', v.model._safe_run, v.model._init_script() + SCENARIOS_SCRIPT)['Response'])
    if len(names) > 1:
        raise _several_scenarios(names, 'Their names can\'t be read from the project file, so open the one to export in '
                                        'Source and use --port')


def _run(args):
    '''Export as the arguments say. Returns the zip file's path and the name of the scenario.'''
    folder = Path(args.out).absolute().parent
    if not folder.is_dir():
        raise BundleError('The folder %s doesn\'t exist' % (folder.name or folder))
    _check_out(Path(args.out), args.project)
    if args.port is not None:
        return _export(veneer.Veneer(port=args.port), args)

    for path in (args.project, args.veneer_exe):
        if not os.path.isfile(path):
            raise BundleError('There is no file %s' % os.path.basename(path))
    scenario = _scenario_to_open(args)
    _say('Starting Source to open the project. This can take a few minutes')
    # The version is for finding the copy of the project that Source leaves, to delete it
    process = start_source(args.veneer_exe, args.project, scenario=scenario,
                           version=_file_version(Path(args.veneer_exe).absolute().with_name('RiverSystem.dll')))
    try:
        try:
            process.wait()
        except SourceStartError as e:
            logger.debug('Output of Source and Veneer:\n%s', '\n'.join(e.output))
            raise BundleError('Source couldn\'t open the project: %s' % (
                _reason(e) or 'it stopped without giving a reason')) from e
        _say('The project is open. Exporting it')
        v = process.client()
        _check_scenario(v, args.scenario)
        return _export(v, args)
    finally:
        try:
            process.stop()
        except Exception as e:
            # That mustn't hide how the export ended
            logger.debug('Could not stop Source', exc_info=True)
            logger.warning('Could not stop Source, so it may still be running (process %d): %s', process.pid, _reason(e))


def _say(text):
    '''Print a line. The console may not be able to show a name in it, or may have gone: neither is a failure.'''
    try:
        try:
            print(text, flush=True)
        except UnicodeEncodeError:
            encoding = sys.stdout.encoding or 'ascii'
            print(text.encode(encoding, 'backslashreplace').decode(encoding), flush=True)
    except (OSError, ValueError):
        logger.debug('Could not print a message', exc_info=True)
        try:
            # Otherwise Python tries again as it ends, and that gives a failure
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass


def main(argv=None):
    '''Run the command. Returns 0, or 1 after printing what went wrong.'''
    parser = _arg_parser()
    args = parser.parse_args(argv)
    if args.project is None:
        if args.with_results:
            parser.error('--with-results needs --project: it would change the settings and clear the runs of an open project')
        if args.veneer_exe:
            parser.error('--veneer-exe is only used with --project')
        if args.scenario is not None:
            parser.error('--scenario is only used with --project. --port exports the scenario open in Source')
    elif not args.veneer_exe:
        parser.error('--project needs --veneer-exe')

    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.WARNING)
    logger.setLevel(logging.INFO)
    try:
        _say('Wrote %s, from the scenario %s' % _run(args))
        return 0
    except Exception as e:
        logger.debug('The export failed', exc_info=True)
        message = str(e) if isinstance(e, BundleError) else '%s: %s' % (type(e).__name__, _reason(e))
        print('Export failed: ' + ' '.join(message.split()), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
