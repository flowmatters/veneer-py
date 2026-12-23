'''
Export a Source project's configuration for import into another system (Ockwa).

BundleExtractor writes the tables SourceExtractor does for the network, runoff, constituent
generation and routing, and adds what an importer needs in order to run the same model: the
time series and functions behind each model input and parameter, the series themselves, and
the period, time step and input set the project is set to run with.

An export is complete or it fails: anything Source doesn't answer in full raises BundleError.

write_bundle writes the export of an open project as one zip file. As a command:

    python -m veneer.bundle --project Model.rsproj --veneer-exe FlowMatters.Source.VeneerCmd.exe --out Model.zip
'''
import argparse
import copy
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
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests

import veneer
import veneer.manage as manage
from veneer.extract_config import SourceExtractor
from veneer.general import _veneer_url_safe_id_string, parse_veneer_date
from veneer.utils import _unicode_literal

logger = logging.getLogger(__name__)

BUNDLE_SCHEMA_VERSION = '2.0.0'

MANIFEST = 'manifest.json'

DATA_SOURCE_PREFIX = '/dataSources/'

SINGLE_RUN = 'RiverSystem.MultiRunning.SingleConfiguration'

FLOW_LABEL = 'downstream_flow_volume'

# Port asked for when opening a project. Veneer takes the next free one if it is in use.
DEFAULT_PORT = 9876

# Defines find_owner(object): [kind, position among the functional units or links, name].
#
# The kind is runoff, routing or link for the objects the exported tables cover, and gauge for
# a gauge's model (positioned among the nodes). It is other for everything else, whose elements
# are looked up only to name them.
#
# Replacing a model can leave its time series and functions recorded in Source. The kind is
# replaced for a runoff or link routing model that nothing in the scenario has any more. That can
# only be said if everything that could have one was looked at, so it depends on every element
# and model being of a type listed here: these hold no such model except where the script looks.
# Any other type, eg from a plugin, makes the kind other.
OWNERS_SCRIPT = '''
import RiverSystem.AbstractFlowRouting as AbstractFlowRouting
import RiverSystem.Nodes.Gauge.GaugeNodeModel as GaugeNodeModel
import TIME.Models.RainfallRunoffModel as RainfallRunoffModel
owners = {}
unknown = []

def check(target, *known):
    if target is not None and target.GetType().FullName not in known:
        unknown.append(target.GetType().FullName)

def check_runoff(model):
    check(model, 'TIME.Models.RainfallRunoff.SimHyd.SimHydCs', 'TIME.Models.RainfallRunoff.GR4J.GR4J',
          'TIME.Models.RainfallRunoff.Sacramento.Sacramento', 'TIME.Models.RainfallRunoff.AWBM.AWBM',
          'TIME.Models.RainfallRunoff.SURM.MusicRR',
          'RiverSystem.Catchments.Models.RainfallRunoffModels.NullRainfallModel',
          'RiverSystem.Catchments.Models.RainfallRunoffModels.ObservedRunoffModel')

def check_routing(model):
    check(model, 'RiverSystem.Flow.StorageRouting', 'RiverSystem.Flow.StraightThroughRouting',
          'RiverSystem.Flow.LaggedFlowRoutingWrapper')

def other(target, name):
    if target is not None:
        owners[target] = ['other', -1, name]

def each(target, name):
    return getattr(target, name, None) or []

# Plugins can add models of their own in the PluginDataModels, GroundWaterModels and ForecastModel
# below. These two are part of Source
for model in each(scenario, 'PluginDataModels'):
    check(model, 'RiverSystem.ScenarioSets.RecorderSets.RecorderSetManager',
          'RiverSystem.ScenarioExplorer.ParameterSet.ParameterSetManager')

network = scenario.Network
for element in network.ConstituentsManagement.Elements:
    name = 'constituents of %s' % element.DisplayName
    data = getattr(element, 'Data', None)
    for model in each(data, 'ProcessingModels'):
        other(model.Model, name + ' / ' + model.Constituent.Name)
    for played in each(data, 'ConstituentPlayedValues'):
        other(played, name + ' / ' + played.Constituent.Name)
    for unit in each(element, 'FunctionalUnitData'):
        for model in each(unit, 'ConstituentModels'):
            for source in each(model, 'ConstituentSources'):
                use = name + ' / ' + unit.DisplayName + ' / ' + model.Constituent.Name
                other(source.GenerationModel, use)
                # Normally the functional unit's, which is recorded as such below
                other(getattr(source.GenerationModel, 'RainfallRunoffModel', None), use)
for variable in network.FunctionManager.Variables:
    other(variable, 'variable ' + variable.Name)
for position, node in enumerate(network.Nodes):
    other(node, 'node ' + node.Name)
    other(node.NodeModel, 'node ' + node.Name)
    check(node, 'RiverSystem.Node')
    check(node.NodeModel, 'RiverSystem.Nodes.Confluence.ConfluenceNodeModel',
          'RiverSystem.Nodes.Gauge.GaugeNodeModel', 'RiverSystem.Nodes.WeirNodeModel')
    check(node.FlowPartitioning)
    # A weir has a reach with its own routing, which isn't among the links
    reach = getattr(node.NodeModel, 'UpstreamReach', None)
    if reach is not None:
        other(reach, 'the reach upstream of node ' + node.Name)
        other(reach.FlowRouting, 'the reach upstream of node ' + node.Name)
        check(reach, 'RiverSystem.WeirUpstreamReach')
        check_routing(reach.FlowRouting)
    if isinstance(node.NodeModel, GaugeNodeModel):
        owners[node.NodeModel] = ['gauge', position, 'node ' + node.Name]
        # The type a gauge starts with
        check(node.NodeModel.ForecastModel, 'RiverSystem.Operations.ForecastModels.TrendForecastModel')
units = 0
for c in network.Catchments:
    other(c, 'catchment ' + c.DisplayName)
    other(getattr(c, 'characteristics', None), 'catchment ' + c.DisplayName)
    check(c, 'RiverSystem.Catchments.Catchment')
    for model in each(c, 'CatchmentModels'):
        check(model)
    for fu in c.FunctionalUnits:
        name = c.DisplayName + ' / ' + fu.definition.Name
        other(fu, 'functional unit ' + name)
        check(fu, 'RiverSystem.Catchments.StandardFunctionalUnit')
        check_runoff(fu.rainfallRunoffModel)
        if fu.rainfallRunoffModel is not None:
            owners[fu.rainfallRunoffModel] = ['runoff', units, name]
        units += 1
for position, link in enumerate(network.Links):
    owners[link] = ['link', position, link.DisplayName]
    check(link, 'RiverSystem.Link')
    check_routing(link.FlowRouting)
    for model in each(link, 'PluginDataModels'):
        check(model)
    for model in each(link, 'GroundWaterModels'):
        check(model, *['RiverSystem.GWSWLink.LinkGW' + name for name in (
            'FluxModel', 'HeadsModel', 'NumericalModel', 'SaturatedConnectionModel', 'UnsaturatedConnectionModel')])
    if link.FlowRouting is not None:
        owners[link.FlowRouting] = ['routing', position, link.DisplayName]

def find_owner(usage):
    target = None if usage.ReflectedItem is None else usage.ReflectedItem.TargetObject
    if target is None:
        return ['other', -1, usage.Name or 'an unknown object']
    if target in owners:
        return owners[target]
    name = usage.Name or 'an object of type ' + target.GetType().FullName
    if not isinstance(target, (RainfallRunoffModel, AbstractFlowRouting)):
        return ['other', -1, name]
    if unknown:
        return ['other', -1, name + ' (not found in the model, but ' + unknown[0] + ' might use it)']
    return ['replaced', -1, name]

def property_of(usage):
    ri = usage.ReflectedItem
    return 'an unknown property' if ri is None or ri.Member is None else ri.Member.Name

def path_of(group):
    # Not FullName, which separates folders by the . that names can hold too
    names = [group.Name]
    folder = group.Parent
    while folder is not None:
        names.insert(0, folder.Name)
        folder = folder.Parent
    return '/'.join(names)
'''

# Lists every use of a time series or function in the scenario, as
# ['time series' or 'function', kind of owner, its position, element, property,
# data source/series or function, whether the series is the one Source uses,
# identifier of the series or function].
#
# The uses come from Source's data and function managers, which hold them for every kind of
# object.
#
# Veneer's own lookup reports only the first series attached to a property, and names it as
# the data source does. An input set can hold a different column under that name, in which
# case Veneer would return that column's values, not the ones Source runs with.
USES_SCRIPT = '''
def describe(what, usage, name, same, identifier):
    return [what] + find_owner(usage) + [property_of(usage), name, same, identifier]

def safe(name):
    return name.replace('#', '').replace('/', '%%2F').replace(':', '')

def name_of(item):
    return item.Data.TimeSeries.name if item.DataInformation is None else item.DataInformation.Name

input_set = [s for s in network.InputSets if s.Name == %s][0]
result = []
for g, group in enumerate(network.DataManager.DataGroups):
    item = group.GetInputSetItem(input_set)
    items = [] if item is None else [item]
    for d, detail in enumerate(group.DataDetails):
        named = [x for i in items for x in i.DataSource.Data if safe(name_of(x)) == safe(detail.Name)]
        for usage in detail.Usages:
            same = True
            if named and usage.ReflectedItem is not None:
                used = network.DataManager.GetUsedTimeSeries(input_set, usage.ReflectedItem)
                same = named[0].Data.TimeSeries is used
            result.append(describe('time series', usage, path_of(group) + '/' + detail.Name, same,
                                   '%%d/%%d' %% (g, d)))
for f, function in enumerate(network.FunctionManager.Functions):
    for usage in function.Usages:
        result.append(describe('function', usage, function.FullName, True, str(f)))
'''

# Defines reloading(group, item): the series of a data source's item that a run needs reloaded,
# which are those both in use and set to reload. A run reloads the item only if there are any, and
# only a source of a kind that can reload. What replaced models leave behind counts as use.
RELOADING_SCRIPT = '''
def reloading(group, item):
    info = item.DataSource.SourceInformation
    if info is None or 'IReloadOnRunDataSource' not in [i.Name for i in info.GetType().GetInterfaces()]:
        return []
    used = [d for detail in group.DataDetails if len(detail.Usages) > 0 for d in detail.AssociatedData]
    return [d for d in item.DataSource.Data if any(d is u for u in used)
            and d.DataInformation is not None and d.DataInformation.ReloadOnRun]
'''

# Says what a run takes from each data source, as [topmost input set, [[name, position of the item
# (the set of time series) used, or -1 for none, input sets whose own item is ignored, whether a run
# reloads it], ...]]
#
# Source uses only the item for the topmost input set that the given one inherits from. An item for
# the given set, or for one between, is ignored.
USED_ITEMS_SCRIPT = RELOADING_SCRIPT + '''
network = scenario.Network
input_set = top = [s for s in network.InputSets if s.Name == %s][0]
below = []
while top.ParentInputSet is not None:
    below.append(top)
    top = top.ParentInputSet
rows = []
for group in network.DataManager.DataGroups:
    items = list(group.InputSetItems)
    used = group.GetInputSetItem(input_set)
    ignored = [s.Name for s in below if any(s in item.InputSets for item in items if item is not used)]
    rows.append([group.Name, ([i for i, item in enumerate(items) if item is used] + [-1])[0], ignored,
                 used is not None and len(reloading(group, used)) > 0])
result = [top.Name, rows]
'''

# Reloads one data source as the start of a run does, by its position. The result is one of
#   ['reloaded', how many of the series in use now have another name in the file]
#   ['unchanged', 0]: a run doesn't reload it
#   ['missing', 0], ['unreadable', 0]: a run would fail, as the file isn't there or can't be used
#   ['period', 0]: a run would fail, as the series in use no longer cover it
#   ['other', 0]: the series come from another scenario, not a file
#
# A run first tells each source where the project is, for relative paths. Until then Source
# can't reload it. Errors aren't returned, as they hold the file's path.
RELOAD_SCRIPT = RELOADING_SCRIPT + '''
from System.IO import File, Path
input_set = [s for s in scenario.Network.InputSets if s.Name == %s][0]
group = scenario.Network.DataManager.DataGroups[%d]
item = group.GetInputSetItem(input_set)
info = item.DataSource.SourceInformation
config = scenario.CurrentConfiguration

def as_named(name):
    # As Source writes a name from a file (DataManager.RestrictName)
    for character in '.,@>\\\\':
        name = name.replace(character, '_')
    return name.strip()

def reload():
    series = reloading(group, item)
    if not series:
        return ['unchanged', 0]
    if not info.GetType().FullName.endswith('.FileCentralDataSource'):
        return ['other', 0]
    before = [d.Data.TimeSeries.name for d in series]
    try:
        info.ProjectPath = Path.GetDirectoryName(scenario.RiverSystemProject.FullFilename) + '\\\\'
        group.Reload(scenario, input_set, True, None)
    except Exception:
        try:
            found = File.Exists(info.FullFilePath)
        except Exception:
            found = True
        return ['unreadable' if found else 'missing', 0]
    # As Source checks it: a monthly series ends at the end of its last month
    if any(d.Data.TimeSeries.Start > config.StartDate or d.Data.TimeSeries.EffectiveEnd < config.EndDate for d in series):
        return ['period', 0]
    if str(group.DataDetailsMatchMethod) == 'ByName':
        return ['reloaded', 0]
    return ['reloaded', len([d for d, name in zip(series, before) if as_named(d.Data.TimeSeries.name) != as_named(name)])]

result = reload()
'''

# Defines is_storage_routing(routing): whether it is Source's storage routing, or based on it
STORAGE_ROUTING_SCRIPT = '''
def is_storage_routing(routing):
    kind = None if routing is None else routing.GetType()
    while kind is not None and kind.FullName != 'RiverSystem.Flow.StorageRouting':
        kind = kind.BaseType
    return kind is not None
'''

# Lists what Source changes in the model when a run starts, which the saved values don't show, as
# [kind, name, count of changes or type of model]. The kinds are
#   typed, file: changes in the input set, or one it inherits from, typed in or read from a file
#   missing, unreadable: that input set's file isn't there, or its changes can't be read
#   snapshot, operations: the run starts from a saved state, or uses operations data
#   plugin: a plugin acts during a run, on what can't be told
#   catchment, link, groundwater: a catchment has a model of its own, or a link has one from a
#     plugin or for groundwater. These act in each time step, and no table states them. A run uses
#     a link's groundwater model only if it is the active one and the routing is storage routing
#
# GetInstructions gives the lines a run applies. Lines starting with // are comments. The changes
# of the parent input set count even if they aren't linked to this set's: Source 6.10 then leaves
# them out of a run, but they would be linked again if the set were edited.
START_CHANGES_SCRIPT = STORAGE_ROUTING_SCRIPT + '''
input_set = [s for s in scenario.Network.InputSets if s.Name == %s][0]
result = []
seen = []

def once(item):
    if item is None or any(x is item for x in seen):
        return False
    seen.append(item)
    return True

def look_in_entry(entry):
    if not once(entry):
        return
    name = entry.InputSet.Name
    from_file = False
    try:
        config = entry.Parameters.Configuration
        from_file = hasattr(config, 'Filename') and config.ReloadOnRun
        lines = [l.strip() for text in config.GetInstructions(scenario) for l in text.splitlines()]
        changes = [l for l in lines if l and not l.startswith('//')]
        if changes:
            result.append(['file' if from_file else 'typed', name, len(changes)])
    except Exception as e:
        result.append(['missing' if from_file and 'not exist' in str(e) else 'unreadable', name, 0])
    look_in_entry(entry.Parent)

def look_in_set(s):
    if not once(s):
        return
    for entry in entries:
        if entry.InputSet is s or entry.InputSet.Name == s.Name:
            look_in_entry(entry)
    look_in_set(s.ParentInputSet)

models = list(scenario.AllPluginDataModels)
entries = [entry for m in models
           if m.GetType().FullName == 'RiverSystem.ScenarioExplorer.ParameterSet.ParameterSetManager'
           for entry in m.ParameterSets]
look_in_set(input_set)

snapshots = scenario.CurrentConfiguration.SnapshotRunningConfiguration
if snapshots is not None and snapshots.UseSnapshotEnabled:
    result.append(['snapshot', '', 0])
operations = scenario.OperationsMaster
if operations is not None and operations.OperationsEnabled:
    result.append(['operations', '', 0])

def add_models(kind, element, models):
    for model in models or []:
        result.append([kind, element.DisplayName, model.GetType().FullName])

for c in scenario.Network.Catchments:
    add_models('catchment', c, c.CatchmentModels)
for link in scenario.Network.Links:
    add_models('link', link, link.PluginDataModels)
    if link.ActiveGroundwaterModel is not None and is_storage_routing(link.FlowRouting):
        add_models('groundwater', link, [link.ActiveGroundwaterModel])

# The part of Source itself that acts during a run. Apart from the input sets' changes, seen
# above, it only records or reports, or takes or uses snapshots
known = ['RiverSystem.' + name for name in (
    'ScenarioExplorer.ParameterSet.ParameterSetManager', 'ScenarioSets.RecorderSets.RecorderSetManager',
    'Utils.RecorderPlugin', 'SnapshotManagement.ScenarioSnapshotManager',
    'Management.ExpressionBuilder.CustomFunctionProvider', 'Catchments.ReportingRegionDataCollector',
    'Metadata.RunMetaDataCollector', 'Metadata.Calibration.CalibrationRunResultsCollector')]
acts = ['IPlugin' + name + '`1' for name in (
    'PreInitialise', 'Initialise', 'RunStart', 'BeforeStep', 'Step', 'AfterStep')]
for m in models:
    if m.GetType().FullName not in known and any(i.Name in acts for i in m.GetType().GetInterfaces()):
        result.append(['plugin', m.GetType().FullName, 0])
'''

# Lists the settings saved with the project that change the flow in a run and that no table states, as
# [kind, name]. UNSTATED has the kinds, and docs/bundle-source-settings.md every setting considered. A setting that makes no difference to the flow is left out:
#   only storage routing reads a link's tables of losses and rating curves. A rating curve matters if
#     the last point has dead storage, or if its widths let rain or evaporation act on the link
#   water that lag routing holds at the start of a run stays there if the lag, rounded to whole time
#     steps, is 0
#   a deactivated node only passes on its flow, as a confluence or a gauge does. But it takes flow
#     from one link and gives it to one link, whatever others it has
#   the network gives a node's type as its model's, so it doesn't show that a confluence or a gauge also
#     splits flow. One with two links downstream and no rule to split flow gives it to neither
#   a run looks for one catchment for each link, and takes the first
#   a series is aggregated only if its time step is shorter than the run's, and without a method for it
#     Source won't run. Series on nothing the tables cover, eg a gauge's observed flow or a model that
#     has been replaced, are left to _check_uses
UNSTATED_SCRIPT = STORAGE_ROUTING_SCRIPT + '''
import TIME.DataTypes.TimeTools as TimeTools
network = scenario.Network
step = scenario.CurrentConfiguration.TimeStep
result = []

def is_set(value):
    return abs(value) > 0

# What has a time series or function on it, as (object, property)
input_set = [s for s in network.InputSets if s.Name == %s][0]
used = [detail for group in network.DataManager.DataGroups for detail in group.DataDetails if len(detail.Usages) > 0]
driven = []
for holder in used + list(network.FunctionManager.Functions):
    for usage in holder.Usages:
        if usage.ReflectedItem is not None and usage.ReflectedItem.Member is not None:
            driven.append((usage.ReflectedItem.TargetObject, usage.ReflectedItem.Member.Name))

def acts(link, name):
    return is_set(getattr(link, name)) or any(target is link and prop == name for target, prop in driven)

def rating_curve_matters(link):
    curves = [] if link.RatingCurveLibrary is None else link.RatingCurveLibrary.Curves
    curves = [list(c.Points) for c in curves if len(c.Points) > 0]
    if any(is_set(points[-1].DeadStorage) for points in curves):
        return True
    return any(is_set(p.Width) for points in curves for p in points) and (
        acts(link, 'Evaporation') or acts(link, 'RainFall'))

for link in network.Links:
    routing = link.FlowRouting
    if link.Deactivated:
        result.append(['link off', link.DisplayName])
        continue
    if is_set(getattr(routing, 'InitialStorage', 0)) and routing.LagTimeInSeconds >= step.GetTimeSpan().TotalSeconds / 2:
        result.append(['lag storage', link.DisplayName])
    if not is_storage_routing(routing):
        continue
    if routing.UseAnalyticalSolution:
        result.append(['analytical', link.DisplayName])
    if not routing.IsGeneric:
        result.append(['piecewise', link.DisplayName])
    if any(is_set(row.LossGain) for row in link.FlowVsLossGainTable):
        result.append(['losses', link.DisplayName])
    if rating_curve_matters(link):
        result.append(['rating curve', link.DisplayName])

passes_flow_on = ['RiverSystem.Nodes.Confluence.ConfluenceNodeModel', 'RiverSystem.Nodes.Gauge.GaugeNodeModel']
for node in network.Nodes:
    if node.Deactivated and (
            node.FlowPartitioning is not None or len(node.UpstreamLinks) > 1 or len(node.DownstreamLinks) > 1
            or (node.NodeModel is not None and node.NodeModel.GetType().FullName not in passes_flow_on)):
        result.append(['node off', node.Name])
    elif not node.Deactivated and node.NodeModel is not None and node.NodeModel.GetType().FullName in passes_flow_on and (
            node.FlowPartitioning is not None or len(node.DownstreamLinks) > 1):
        result.append(['splits flow', node.Name])

tabled = {}        # what the tables state the series of
for link in network.Links:
    tabled[link] = tabled[link.FlowRouting] = True
taken = []
for c in network.Catchments:
    for fu in c.FunctionalUnits:
        tabled[fu.rainfallRunoffModel] = True
        # Source doesn't run a unit with an area of 0, to this precision
        if not fu.IsActive and fu.areaInSquareMeters > 1e-8:
            result.append(['unit off', c.DisplayName + ' / ' + fu.definition.Name])
    if c.DownstreamLink is None:
        continue
    if any(link is c.DownstreamLink for link in taken):
        result.append(['shared link', '%%s (%%s)' %% (c.DisplayName, c.DownstreamLink.DisplayName)])
    taken.append(c.DownstreamLink)

for group in network.DataManager.DataGroups:
    item = group.GetInputSetItem(input_set)
    data = [] if item is None else list(item.DataSource.Data)
    for detail in group.DataDetails:
        if not any(usage.ReflectedItem is not None and usage.ReflectedItem.TargetObject is not None
                   and usage.ReflectedItem.TargetObject in tabled for usage in detail.Usages):
            continue
        name = group.Name + ' / ' + detail.Name
        try:
            shorter = [d for d in detail.AssociatedData if any(d is x for x in data)
                       and not TimeTools.SmallerTimeStep(step, d.Data.TimeSeries.timeStep) == step]
        except Exception:
            # Source can't compare some steps, eg irregular ones
            result.append(['unclear step', name])
            continue
        if not shorter:
            continue
        if any(d.DataInformation is None or str(d.DataInformation.AggregationMethod) == 'NotSet' for d in shorter):
            result.append(['not aggregated', name])
        else:
            result.append(['aggregated', name])
'''

# What to say of each kind above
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

# Says where the runoff from a link's catchment enters it in a run, as [whether at the end, [[link,
# type of routing], ...]]. The links listed are those whose tables can't state it: straight
# through routing doesn't depend on it, and storage routing has a property for it.
#
# That property isn't saved. Only the start of a run sets it, from this option of the scenario, so
# until then it has nothing to do with it. GetScenarioConfiguration would add a missing
# configuration to the scenario. A new one, not added, gives the default.
RUNOFF_ENTRY_SCRIPT = '''
from System.Reflection import BindingFlags
from RiverSystem.ScenarioConfiguration import CatchmentsConfiguration
anywhere = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
saved = [c for c in scenario.GetType().GetField('_scenarioConfigurations', anywhere).GetValue(scenario)
         if c.GetType().FullName == 'RiverSystem.ScenarioConfiguration.CatchmentsConfiguration']
stated = ['RiverSystem.Flow.' + name for name in ('StorageRouting', 'StraightThroughRouting')]
result = [(saved + [CatchmentsConfiguration()])[0].RunOffAtEnd,
          [[link.DisplayName, link.FlowRouting.GetType().FullName] for link in scenario.Network.Links
           if link.FlowRouting is not None and link.FlowRouting.GetType().FullName not in stated]]
'''

# Routing, of the kinds whose tables can't state where runoff enters, that can add it at the end of the
# link instead. Any other, eg Muskingum, loses runoff added there
LAGS = ['RiverSystem.Flow.LaggedFlowRoutingWrapper', 'RiverSystem.Flow.LaurensonLagWrapper']

# Stops Source saving the results or log of a run to files, usually beside the project, and
# lists anything still set to do so
STOP_SAVING_SCRIPT = '''
import RiverSystem.ScenarioConfiguration.RunResultsExportConfiguration as RunResultsExportConfiguration
import RiverSystem.ScenarioConfiguration.RunLogConfiguration as RunLogConfiguration
result = []
for name, config in (('RunResultsExportConfiguration', scenario.GetScenarioConfiguration[RunResultsExportConfiguration]()),
                     ('RunLogConfiguration', scenario.GetScenarioConfiguration[RunLogConfiguration]())):
    if config is not None:
        config.AutoExport = False
        if config.AutoExport:
            result.append(name)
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
    def __init__(self, v, dest, allow_changes_in_memory=False, **kwargs):
        super().__init__(v, dest, **kwargs)
        self.allow_changes_in_memory = allow_changes_in_memory

    def extract_source_config(self):
        self.current_dest = self.dest
        self._ensure()

        self.progress('Getting the network')
        self.network = _query('network', self.v.retrieve_json, '/network')
        self._check_has_model()

        self.progress('Getting data sources')
        self.data_sources = _query('data_sources', self.v.data_sources)
        self.input_set = self._current_input_set()
        self._check_start_changes()
        self._check_unstated()
        self._find_used_items()

        self._extract_run_configuration()
        self._extract_structure()
        runoff = self._extract_runoff_configuration()
        self._extract_generation_configuration()
        links = self._extract_routing_configuration()
        self._check_uses({'runoff': runoff, 'routing': links, 'link': links})
        # Only now are the exported series known. The tables above hold their names, not their values
        paths = set(runoff['time series'].values())
        self._warn_of_ignored_data(paths)
        self._reload_data_sources(paths)
        self._extract_input_series(paths)

    def write_csv(self, fn, df):
        # Without the time in the compressed file, so an unchanged project gives the same files
        self._ensure()
        df.to_csv(os.path.join(self.current_dest, fn + '.csv.gz'), compression={'method': 'gzip', 'mtime': 0})

    def _check_has_model(self):
        '''Refuse a scenario without subcatchments, as only catchment models can be imported.'''
        features = self.network['features']
        if any(f['properties'].get('feature_type') == 'catchment' for f in features):
            return
        raise BundleError('The open scenario, %s, has no %s. If the model is in another scenario, open that one' % (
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
        plugins = []
        elements = {}
        for kind, name, count in model.simplify_response(response) or []:
            if kind == 'plugin':
                plugins.append(name)
                continue
            if kind in ('catchment', 'link', 'groundwater'):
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
            problems.append({
                'catchment': 'catchment%s %s ha%s a catchment model (%s), which runs in every time step and can '
                             'change the flow from the catchment',
                'link': 'link%s %s ha%s a model from a plugin (%s), which can change the link during a run',
                'groundwater': 'link%s %s ha%s a groundwater model (%s), which moves water between the link and the '
                               'groundwater and so changes the flow in the link',
            }[kind] % ('s' if len(names) > 1 else '', ', '.join(names), 've' if len(names) > 1 else 's', model_type)
                + '. The export can\'t include it. If the model isn\'t needed, remove it and save the project under a '
                  'new name')
        if problems:
            raise BundleError('Source would change the model when a run starts, so the exported values might not be '
                              'the ones a run uses', problems=problems)
        self._check_plugins(plugins)

    def _check_unstated(self):
        '''Refuse a project with settings that change the flow in a run and that no table states.'''
        model = self.v.model
        script = model._init_script() + UNSTATED_SCRIPT % _unicode_literal(self.input_set)
        response = _query('settings that change the flow', model._safe_run, script)['Response']
        found = {}
        for kind, name in model.simplify_response(response) or []:
            found.setdefault(kind, []).append(name)
        if found:
            raise BundleError(
                'The project has settings that the export can\'t include, and that change the flow in a run or prevent one',
                problems=['%s: %s' % (UNSTATED[kind], ', '.join(names)) for kind, names in found.items()],
                advice='If the model can do without them, change them in Source and save the project under a new name')

    def _check_plugins(self, names):
        '''Refuse a project with plugin models, given by name, that act during a run in unknown ways.'''
        if names:
            message = ('The export can\'t tell what these plugin models change during a run, so the exported values '
                       'might not be the ones a run uses: %s. If they aren\'t needed, remove them from the project, or '
                       'open the project in a Source without that plugin' % ', '.join(names))
            raise BundleError(message)           # to only warn: logger.warning(message)

    def _sources_of(self, paths):
        '''The positions of the data sources of the series at these paths.'''
        ids = {DATA_SOURCE_PREFIX + self._split_path(path)[0] for path in paths}
        return [position for position, source in enumerate(self.data_sources) if source['id'] in ids]

    def _warn_of_ignored_data(self, paths):
        for position in self._sources_of(paths):
            ignored = self.ignored_sets[position]
            if ignored and self.used_items[position] >= 0:
                logger.warning('Data source %s has data for input set%s %s, which Source ignores in a run. The export, '
                               'like a run, uses the data for %s, the topmost input set that %s inherits from',
                               self.data_sources[position]['Name'], 's' if len(ignored) > 1 else '',
                               ', '.join(ignored), self.top_input_set, self.input_set)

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
        for position, name in reloading:
            self._reload_data_source(position, name)
        # What Veneer said of them, such as their periods, may have changed
        self.data_sources = _query('data_sources', self.v.data_sources)
        self._find_used_items()

    def _reload_data_source(self, position, name):
        model = self.v.model
        script = model._init_script() + RELOAD_SCRIPT % (_unicode_literal(self.input_set), position)
        response = _query('Reloading data source %s' % name, model._safe_run, script)['Response']
        outcome, renamed = model.simplify_response(response) or ['nothing', 0]
        if outcome == 'unchanged':
            return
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
        self.analysis_type = get(config + 'GetType().FullName')
        if self.analysis_type != SINGLE_RUN:
            self.analysis_name = get(config + 'Name')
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
            # Formatted by Source: str() of a date depends on the computer's locale
            'start_date': get(config + 'StartDate.ToString("yyyy-MM-dd")'),
            'end_date': get(config + 'EndDate.ToString("yyyy-MM-dd")'),
            'time_step': get(config + 'TimeStep.Name'),
            'timestep_seconds': int(seconds) if seconds.is_integer() else seconds,
        }
        self.write_json('run_config', self.run_config)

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
        script = model._init_script() + OWNERS_SCRIPT + USES_SCRIPT % _unicode_literal(self.input_set)
        response = _query('uses of time series and functions', model._safe_run, script)['Response']

        passive_gauges, problems = self._check_gauges()
        covered = {}
        replaced = {}
        for what, kind, position, element, prop, name, is_used, identifier in model.simplify_response(response):
            if kind in exported:
                # Source can record one series twice on a property
                uses = covered.setdefault((what, kind, position, element, prop), {})
                uses[identifier] = (name, is_used and uses.get(identifier, (name, True))[1])
            elif kind == 'replaced':
                replaced.setdefault((what, name, identifier), []).append('%s of %s' % (prop, element))
            elif (what, kind, prop) == ('time series', 'gauge', 'GaugingFlow') and position in passive_gauges:
                logger.warning('%s has observed flow (time series %s). It doesn\'t affect the simulation, '
                               'and the observations are not exported.', element, name)
            else:
                problems.append('%s of %s: %s %s is on something the export doesn\'t cover' % (
                    prop, element, what, name))

        # An object that isn't in the model can't affect a run
        for (what, name, _), uses in replaced.items():
            logger.warning('%d use%s of %s %s left over from models that have been replaced; not exported (%s%s)',
                           len(uses), '' if len(uses) == 1 else 's', what, name, ', '.join(uses[:3]),
                           ', ...' if len(uses) > 3 else '')

        for (what, kind, position, element, prop), uses in covered.items():
            uses = list(uses.values())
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
            raise BundleError('The project can\'t be exported completely (%d problem(s))' % len(problems),
                              problems=problems)

    def _extract_structure(self):
        catchments = self.v.model.catchment
        fus = _query('get_functional_unit_types', catchments.get_functional_unit_types)
        constituents = _query('get_constituents', self.v.model.get_constituents)
        sources = _query('get_constituent_sources', self.v.model.get_constituent_sources)
        if len(sources) != 1:
            raise BundleError('Expected one constituent source, but the project has %d: %s' % (
                len(sources), ', '.join(sources)))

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
        Whether a run adds the runoff from a catchment at the start of its link. Refuse a project
        where it does and the table of a link's routing can't say so.
        '''
        model = self.v.model
        response = _query('where runoff enters links', model._safe_run, model._init_script() + RUNOFF_ENTRY_SCRIPT)
        at_end, others = model.simplify_response(response['Response'])
        if not at_end and others:
            message = ('The project is set to add the runoff from each catchment at the start of each link, not at its '
                       'end. The export doesn\'t support that for the routing of: %s' % ', '.join(
                           '%s (%s)' % (name, kind) for name, kind in others))
            if all(kind in LAGS for _, kind in others):
                message += ('. If it doesn\'t matter for your use, set the project to add the runoff at the end and save '
                            'it under a new name')
            raise BundleError(message)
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
        # Sorted because their order can change from run to run
        inputs = {m: sorted(_query('find_inputs', find.find_inputs, m)) for m in types}
        parameters = {m: sorted(_query('find_parameters', find.find_parameters, m)) for m in types}
        either = {m: _without_repeats(inputs[m] + parameters[m]) for m in types}
        members = {m: _query('find_properties', find.find_properties, m) for m in types}
        source = _checked(source, models, members)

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


def _checked_contents(folder, model_name, status):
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

    patterns = _private_patterns(status)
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
    problems give the reasons one by one.
    '''
    out = Path(out_path)
    part = Path(str(out) + '.part')
    status = _query('status', v.status)
    if not isinstance(status, dict) or not status.get('SourceVersion'):
        raise BundleError('Veneer didn\'t report the version of Source')

    temporary = tempfile.mkdtemp(prefix='veneer-bundle-')
    made = [temporary]
    try:
        folder = os.path.join(temporary, 'bundle')
        extractor = BundleExtractor(v, folder, allow_changes_in_memory=allow_changes_in_memory)
        extractor.extract_source_config()
        if with_results:
            extractor.check_results_possible()
        contents, manifest = _checked_contents(folder, model_name, status)

        if with_results:
            extractor.extract_flow_results()
            contents, manifest = _checked_contents(folder, model_name, status)

        try:
            with zipfile.ZipFile(str(part), 'w', zipfile.ZIP_DEFLATED) as z:
                made.append(str(part))
                z.writestr(MANIFEST, manifest)
                for name in sorted(contents):
                    z.write(str(contents[name]), name)
            os.replace(str(part), str(out))
        except OSError as e:
            raise BundleError('Could not write %s: %s' % (out, e)) from e
    finally:
        _delete(made)
    return out


def _arg_parser():
    parser = argparse.ArgumentParser(
        prog='python -m veneer.bundle', description='Export a Source project as a zip file for import into Ockwa.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--port', type=int, help='Port of a running Veneer, with the project open and scripts allowed')
    source.add_argument('--project', help='Source project file to open')
    parser.add_argument('--veneer-exe', help='Veneer command line program to open --project with')
    parser.add_argument('--out', required=True, help='Zip file to write')
    parser.add_argument('--model-name', help='Name for the model (default: the project file\'s name)')
    parser.add_argument('--with-results', action='store_true',
                        help='Also run the model and include the daily flow of each link (with --project only)')
    return parser


def _export(port, args):
    v = veneer.Veneer(port=port)
    try:
        status = v.status()
    except requests.exceptions.ConnectionError as e:
        raise BundleError('Could not connect to Veneer on port %d. Is it running?' % port) from e
    name = args.model_name or ntpath.splitext(ntpath.basename(
        status.get('ProjectFullFilename') or status.get('ProjectFile') or ''))[0]
    if not name:
        raise BundleError('The project has no file name to name the model by. Use --model-name')
    # A project opened by this command is closed without saving. One on a port is the user's
    return write_bundle(v, args.out, name, with_results=args.with_results,
                        allow_changes_in_memory=args.project is not None)


def _run(args):
    folder = Path(args.out).absolute().parent
    if not folder.is_dir():
        raise BundleError('The folder %s doesn\'t exist' % folder)
    if args.port is not None:
        return _export(args.port, args)

    for path in (args.project, args.veneer_exe):
        if not os.path.isfile(path):
            raise BundleError('There is no file %s' % path)
    processes, ports = manage.start(
        os.path.abspath(args.project), n_instances=1, ports=DEFAULT_PORT, veneer_exe=args.veneer_exe,
        quiet=True, script=True, startup_timeout=3600, return_log_paths=False)[:2]
    try:
        return _export(ports[0], args)
    finally:
        manage.kill_all_now(processes)


def main(argv=None):
    '''Run the command. Returns 0, or 1 after printing what went wrong.'''
    parser = _arg_parser()
    args = parser.parse_args(argv)
    if args.project is None:
        if args.with_results:
            parser.error('--with-results needs --project: it would change the settings and clear the runs of an open project')
        if args.veneer_exe:
            parser.error('--veneer-exe is only used with --project')
    elif not args.veneer_exe:
        parser.error('--project needs --veneer-exe')

    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.WARNING)
    logger.setLevel(logging.INFO)
    try:
        print('Wrote %s' % _run(args))
        return 0
    except Exception as e:
        message = str(e) if isinstance(e, BundleError) else '%s: %s' % (type(e).__name__, e)
        print('Export failed: ' + ' '.join(message.split()), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
