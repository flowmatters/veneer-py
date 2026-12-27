'''
The scripts that veneer.bundle runs inside Source, in its IronPython.

Each works on the open scenario. Those with a comment that says so define functions for the scripts
added after them. The others leave their answer in result. A %s or %d takes a value, such as the name
of the input set, so in those scripts a % of the script's own is written %%.
'''

# Defines unknown_plugin_models(): the scenario's plugin models that aren't part of Source itself. Some
# are saved with the project. Others, the runtime ones, each plugin adds to every open project, and so
# does Source. Source's own only record, report, hold settings, or take or use snapshots, apart from
# the input sets' changes, which START_CHANGES_SCRIPT looks at. Names are from Source 6.10, except as
# noted
#
# Also is_sources_own(object): whether its type is part of Source itself, not of a plugin. Source's own
# assemblies are in one folder and name one company, and only a type whose assembly has both counts. And
# element_plugin_models(): the models that plugins have put on links and catchments.
PLUGIN_MODELS_SCRIPT = '''
from System.Reflection import AssemblyCompanyAttribute

source_plugin_models = ['Source.Debugger.DebuggerConfigurationManager'] + ['RiverSystem.' + name for name in (
    # Saved with the project
    'ScenarioExplorer.ParameterSet.ParameterSetManager', 'ScenarioSets.RecorderSets.RecorderSetManager',
    # Runtime
    'Utils.RecorderPlugin', 'SnapshotManagement.ScenarioSnapshotManager', 'Results.ResultsExporter',
    'Operations.TabularColumnFormatting.TabularEditor.Recording.OperationsDynamicRecorderSet',
    'Management.ExpressionBuilder.CustomFunctionProvider', 'Catchments.ReportingRegionDataCollector',
    'Metadata.RunMetaDataCollector', 'Metadata.Calibration.CalibrationRunResultsCollector',
    'Metadata.UI.RunLog.RunLogCollector', 'Nodes.MultiConnector.Managers.MultiConnectorManager',
    'Simulation.AnalysisTypes.CalibrationObjectiveElementsRecorderSetSource',
    # The names of two of them in 5.16 to 5.50
    'Metadata.RunLog.RunLogCollector', 'Operations.TabularColumnFormatting.OperationsDynamicRecorderSet',
    # A plugin that comes with Source. It only adds up the constituents that a run reports
    'Plugins.ConstituentTotaliser.ConstituentTotaliser')]

def unknown_plugin_models():
    return [m for m in scenario.AllPluginDataModels if m.GetType().FullName not in source_plugin_models]

def plugin_of(target):
    return target.GetType().Assembly.GetName().Name

def origin_of(target):
    # The folder and company of its assembly, or None if it doesn't state both
    assembly = target.GetType().Assembly
    try:
        location = assembly.Location
    except Exception:
        return None                    # one made in memory, which has no file
    companies = [a.Company for a in assembly.GetCustomAttributes(AssemblyCompanyAttribute, False)]
    if not location or not companies or not companies[0]:
        return None
    # Source gives one folder in capitals for some assemblies and not for others
    return [location.rsplit('\\\\', 1)[0].lower(), companies[0]]

def is_sources_own(target):
    own = origin_of(scenario)
    if own is None:
        raise Exception("Couldn't tell which models are Source's own")
    return origin_of(target) == own

def element_plugin_models():
    network = scenario.Network
    models = [m for link in network.Links for m in link.PluginDataModels or []]
    models += [m for c in network.Catchments for m in c.CatchmentModels or []]
    return [m for m in models if not is_sources_own(m)]
'''

# Defines find_owner(object): [kind, position among the functional units or links, name].
#
# The kind is runoff, routing or link for the objects the exported tables cover, gauge for a gauge's
# model (positioned among the nodes), and constituent for a constituent's models and played values. It
# is other for everything else, whose elements are looked up only to name them.
#
# Replacing a model can leave its time series and functions recorded in Source. The kind is
# replaced for a runoff or link routing model that nothing in the scenario has any more. That can
# only be said if everything that could have one was looked at, so it depends on every element
# and model being of a type listed here: these hold no such model except where the script looks.
# Any other type of Source's own, of an element or of anything on a node makes the kind other.
#
# The same goes for a constituent's generation or filter model, which must also not be in an unlisted
# constituent model or an unlisted type of constituent data. An in-stream model that isn't found is
# other: Source keeps copies of these, one for each division of a link, in places not looked at here.
#
# Plugin models on the scenario, links and catchments are reported to the user, as what they do isn't
# known, and the tables give the types of runoff and routing models. So a plugin's model in those places
# doesn't make the kind other: it is plugin for something of the plugin's, and unsure for a model that
# would be replaced, but that the plugin might use. A model that Source itself has added to the
# scenario, in a version not checked, counts as a plugin's, but no other object of Source's is taken
# for its.
OWNERS_SCRIPT = PLUGIN_MODELS_SCRIPT + '''
import RiverSystem.AbstractFlowRouting as AbstractFlowRouting
import RiverSystem.Nodes.Gauge.GaugeNodeModel as GaugeNodeModel
import TIME.Models.RainfallRunoffModel as RainfallRunoffModel
owners = {}
unknown = []
# Plugins can also add models of their own in the PluginDataModels, GroundWaterModels and
# ForecastModel below
plugin_models = unknown_plugin_models() + element_plugin_models()
# The names of the assemblies of these and of the plugins' other types that are found below
plugins = set([plugin_of(m) for m in plugin_models])
# What constituents have that could hold another model. Unlisted types of Source's own, or of data from
# anyone, could hold a constituent model. A plugin's types could hold any model
unknown_constituents = []
plugin_constituents = []

def check_strictly(target, *known):
    # For what isn't only a model that the plugin added: a plugin's type is as unknown as one of Source's own
    if target is not None and target.GetType().FullName not in known:
        unknown.append(target.GetType().FullName)

def check(target, *known):
    if target is not None and target.GetType().FullName not in known:
        if is_sources_own(target):
            unknown.append(target.GetType().FullName)
        else:
            plugins.add(plugin_of(target))

def check_runoff(model):
    check(model, 'TIME.Models.RainfallRunoff.SimHyd.SimHydCs', 'TIME.Models.RainfallRunoff.GR4J.GR4J',
          'TIME.Models.RainfallRunoff.Sacramento.Sacramento', 'TIME.Models.RainfallRunoff.AWBM.AWBM',
          'TIME.Models.RainfallRunoff.SURM.MusicRR',
          'RiverSystem.Catchments.Models.RainfallRunoffModels.NullRainfallModel',
          'RiverSystem.Catchments.Models.RainfallRunoffModels.ObservedRunoffModel')

def check_routing(model, check=check):
    check(model, 'RiverSystem.Flow.StorageRouting', 'RiverSystem.Flow.StraightThroughRouting',
          'RiverSystem.Flow.LaggedFlowRoutingWrapper')

def other(target, name, kind='other'):
    if target is not None:
        owners[target] = [kind, -1, name]

def constituent(target, name):
    other(target, name, 'constituent')
    if target is not None:
        check_constituent(target, constituent_models)

checked = {}

def check_constituent(target, known, is_data=False):
    # Once for each type, as a large project has hundreds of thousands of models
    kind = target.GetType()
    if kind in checked:
        return
    checked[kind] = True
    if kind.FullName in known:
        return
    own = is_sources_own(target)
    if own or is_data:
        unknown_constituents.append(kind.FullName)
    if not own:
        plugin_constituents.append(kind.FullName)

constituent_models = [
    'RiverSystem.Catchments.Models.ContaminantGenerationModels.' + name for name in (
        'EmcDwcCGModel', 'ExportRateModel', 'NilConstituent', 'ObservedCGModel', 'SedNetCGModel', 'SedNetCGModelFlowInMM')] + [
    'RiverSystem.Catchments.Models.ContaminantFilteringModels.' + name for name in (
        'LoadBasedNutrientDeliveryRatio', 'LoadBasedSedimentDeliveryRatio', 'Music_K_CStar_E2', 'PassThroughFilter',
        'PercentageRemovalFilter')] + [
    'RiverSystem.Catchments.Models.RiparianParticulateModel.RiparianParticulateFilter'] + [
    'RiverSystem.Quality.SourceSinkModels.' + name for name in (
        'LinkConstituentDecayModel', 'NullLinkInstreamModel', 'NutrientTransportEMSS', 'SedimentTransportEMSS',
        'NullStorageInstreamModel', 'StorageConstituentDecayModel')]
constituent_data = ['RiverSystem.Constituents.%sConstituentData' % name for name in (
    'CatchmentElement', 'LinkElement', 'NetworkElement', 'StorageElement', 'GroundWaterRouting')] + [
    'RiverSystem.Nodes.Gauge.GaugeElementConstituentData']

def is_generation_or_filter(target):
    kind = target.GetType()
    while kind is not None:
        if kind.FullName in ('RiverSystem.Catchments.Models.BaseConstituentGenerationModel',
                             'RiverSystem.Catchments.Models.BaseFilteringModel'):
            return True
        kind = kind.BaseType
    return False

def each(target, name):
    return getattr(target, name, None) or []

network = scenario.Network
for element in network.ConstituentsManagement.Elements:
    name = 'constituents of %s' % element.DisplayName
    data = getattr(element, 'Data', None)
    check_constituent(element, constituent_data, True)
    for model in each(data, 'ProcessingModels'):
        constituent(model.Model, name + ' / ' + model.Constituent.Name)
    for played in each(data, 'ConstituentPlayedValues'):
        other(played, name + ' / ' + played.Constituent.Name, 'constituent')
    for unit in each(element, 'FunctionalUnitData'):
        for model in each(unit, 'ConstituentModels'):
            for source in each(model, 'ConstituentSources'):
                use = name + ' / ' + unit.DisplayName + ' / ' + model.Constituent.Name
                constituent(source.GenerationModel, use)
                constituent(source.FilterModel, use)
                # Normally the functional unit's, which is recorded as such below
                other(getattr(source.GenerationModel, 'RainfallRunoffModel', None), use)
for variable in network.FunctionManager.Variables:
    other(variable, 'variable ' + variable.Name)
for position, node in enumerate(network.Nodes):
    other(node, 'node ' + node.Name)
    other(node.NodeModel, 'node ' + node.Name)
    check_strictly(node, 'RiverSystem.Node')
    check_strictly(node.NodeModel, 'RiverSystem.Nodes.Confluence.ConfluenceNodeModel',
                   'RiverSystem.Nodes.Gauge.GaugeNodeModel', 'RiverSystem.Nodes.WeirNodeModel')
    check_strictly(node.FlowPartitioning)
    # A weir has a reach with its own routing, which isn't among the links
    reach = getattr(node.NodeModel, 'UpstreamReach', None)
    if reach is not None:
        other(reach, 'the reach upstream of node ' + node.Name)
        other(reach.FlowRouting, 'the reach upstream of node ' + node.Name)
        check_strictly(reach, 'RiverSystem.WeirUpstreamReach')
        check_routing(reach.FlowRouting, check_strictly)
    if isinstance(node.NodeModel, GaugeNodeModel):
        owners[node.NodeModel] = ['gauge', position, 'node ' + node.Name]
        # The type a gauge starts with
        check_strictly(node.NodeModel.ForecastModel, 'RiverSystem.Operations.ForecastModels.TrendForecastModel')
units = 0
for c in network.Catchments:
    other(c, 'catchment ' + c.DisplayName)
    other(getattr(c, 'characteristics', None), 'catchment ' + c.DisplayName)
    check_strictly(c, 'RiverSystem.Catchments.Catchment')
    for model in each(c, 'CatchmentModels'):
        check(model)
    for fu in c.FunctionalUnits:
        name = c.DisplayName + ' / ' + fu.definition.Name
        other(fu, 'functional unit ' + name)
        check_strictly(fu, 'RiverSystem.Catchments.StandardFunctionalUnit')
        check_runoff(fu.rainfallRunoffModel)
        if fu.rainfallRunoffModel is not None:
            owners[fu.rainfallRunoffModel] = ['runoff', units, name]
        units += 1
for position, link in enumerate(network.Links):
    owners[link] = ['link', position, link.DisplayName]
    check_strictly(link, 'RiverSystem.Link')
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
    if any(target is m for m in plugin_models):
        return ['plugin', -1, name]
    could_hold = unknown
    if is_generation_or_filter(target):
        could_hold = unknown + unknown_constituents
    elif not isinstance(target, (RainfallRunoffModel, AbstractFlowRouting)):
        # With an unknown element or model, it could belong to that instead
        if not unknown and plugin_of(target) in plugins and not is_sources_own(target):
            return ['plugin', -1, name]
        return ['other', -1, name]
    if could_hold:
        return ['other', -1, name + ' (not found in the model, but ' + could_hold[0] + ' might use it)']
    return ['unsure' if plugins or plugin_constituents else 'replaced', -1, name]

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

# Says what the tables don't of the runoff, routing and constituent models, as
#   types: [[type, whether it is Source's own], ...], each once
#   filters: [[type, whether it is Source's own, place, whether it changes the flow], ...], for each
#     constituent filter but Source's own PassThroughFilter, which does nothing. Source starts with it
#   unread: [type of constituent data, ...] whose in-stream models couldn't be read
#   members: [[type, names of its members], ...] for each plugin's type. Asking about a type by its name
#     isn't possible for every name, eg not for Wet<Plain>
#
# A filter changes the flow if it has the interface that Source uses for that, named here as in 6.10.
# None of Source's own had it.
#
# An export promises that the filters were looked at. So nothing on the way to them may be passed over
# if it is missing, as it would be in a version of Source with other names: that must raise an error.
# One that is there but null is only empty.
MODEL_FACTS_SCRIPT = PLUGIN_MODELS_SCRIPT + '''
import RiverSystem.Constituents.CatchmentElementConstituentData as CatchmentElementConstituentData
flow_modifier = 'RiverSystem.Catchments.Models.IConstituentFilterModelFlowModifier'
passes_through = 'RiverSystem.Catchments.Models.ContaminantFilteringModels.PassThroughFilter'
types = []
filters = []
unread = []
members = []
looked_at = {}

def look_at(model):
    kind = model.GetType()
    if kind not in looked_at:
        looked_at[kind] = [kind.FullName, is_sources_own(model)]
        if looked_at[kind] not in types:
            types.append(looked_at[kind])
        if not looked_at[kind][1]:
            members.append([kind.FullName, [str(name) for name in dir(model)]])
    return looked_at[kind]

network = scenario.Network
models = [fu.rainfallRunoffModel for c in network.Catchments for fu in c.FunctionalUnits]
models += [link.FlowRouting for link in network.Links]
for element in network.ConstituentsManagement.Elements or []:
    if not isinstance(element, CatchmentElementConstituentData):
        if hasattr(element, 'Data') and (element.Data is None or hasattr(element.Data, 'ProcessingModels')):
            in_stream = [] if element.Data is None else element.Data.ProcessingModels or []
            models += [processing.Model for processing in in_stream]
        elif element.GetType().FullName not in unread:
            unread.append(element.GetType().FullName)
        continue
    for unit in element.FunctionalUnitData or []:
        for constituent in unit.ConstituentModels or []:
            for source in constituent.ConstituentSources or []:
                models.append(source.GenerationModel)
                if source.FilterModel is None:
                    continue
                changes_flow = flow_modifier in [i.FullName for i in source.FilterModel.GetType().GetInterfaces()]
                if not changes_flow and look_at(source.FilterModel) == [passes_through, True]:
                    continue
                place = ' / '.join([element.DisplayName, unit.DisplayName, constituent.Constituent.Name])
                filters.append(look_at(source.FilterModel) + [place, changes_flow])
for model in models:
    if model is not None:
        look_at(model)
result = {'types': types, 'filters': filters, 'unread': unread, 'members': members}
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
# [kind, name, count of changes, type of model or plugin]. The kinds are
#   typed, file: changes in the input set, or one it inherits from, typed in or read from a file
#   missing, unreadable: that input set's file isn't there, or its changes can't be read
#   snapshot, operations: the run starts from a saved state, or uses operations data
#   plugin: a plugin's model, named by its type, which could act during a run, on what can't be told
#   catchment, link, groundwater: a catchment or a link has a model, or a link one for groundwater,
#     that is part of Source itself. These act in each time step, and no table states them. A run uses
#     a link's groundwater model only if it is the active one and the routing is storage routing
#   plugin on catchment, plugin on link, plugin groundwater: the same, but the model is a plugin's. The
#     first two are also for a link, a catchment or a functional unit in it whose own type is a plugin's
#
# GetInstructions gives the lines a run applies. Lines starting with // are comments. The changes
# of the parent input set count even if they aren't linked to this set's: Source 6.10 then leaves
# them out of a run, but they would be linked again if the set were edited.
START_CHANGES_SCRIPT = PLUGIN_MODELS_SCRIPT + STORAGE_ROUTING_SCRIPT + '''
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

entries = [entry for m in scenario.AllPluginDataModels
           if m.GetType().FullName == 'RiverSystem.ScenarioExplorer.ParameterSet.ParameterSetManager'
           for entry in m.ParameterSets]
look_in_set(input_set)

snapshots = scenario.CurrentConfiguration.SnapshotRunningConfiguration
if snapshots is not None and snapshots.UseSnapshotEnabled:
    result.append(['snapshot', '', 0])
operations = scenario.OperationsMaster
if operations is not None and operations.OperationsEnabled:
    result.append(['operations', '', 0])

def add_type(kind, element, target):
    if not is_sources_own(target):
        result.append([kind, element.DisplayName, target.GetType().FullName])

def add_models(kind, plugin_kind, element, models):
    for model in models or []:
        result.append([kind if is_sources_own(model) else plugin_kind, element.DisplayName, model.GetType().FullName])

for c in scenario.Network.Catchments:
    add_type('plugin on catchment', c, c)
    for fu in c.FunctionalUnits:
        add_type('plugin on catchment', c, fu)
    add_models('catchment', 'plugin on catchment', c, c.CatchmentModels)
for link in scenario.Network.Links:
    add_type('plugin on link', link, link)
    add_models('link', 'plugin on link', link, link.PluginDataModels)
    if link.ActiveGroundwaterModel is not None and is_storage_routing(link.FlowRouting):
        add_models('groundwater', 'plugin groundwater', link, [link.ActiveGroundwaterModel])

for m in unknown_plugin_models():
    result.append(['plugin', m.GetType().FullName, plugin_of(m)])
'''

# Lists the settings saved with the project that change the flow in a run and that no table states, as
# [kind, name]. veneer.bundle.UNSTATED has the kinds, and docs/bundle-source-settings.md every setting considered. A setting that makes no difference to the flow is left out:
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
#     has been replaced, are left to _check_uses. So are those on a plugin's runoff or routing model that
#     aren't exported: on anything but an input, or on a model without tables
#
# It takes the name of the input set, and [[type, whether it has tables], ...] of the plugins' models.
UNSTATED_SCRIPT = STORAGE_ROUTING_SCRIPT + '''
import TIME.DataTypes.TimeTools as TimeTools
from TIME.Core.Metadata import InputAttribute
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

def matters_when_off(node):
    return (node.FlowPartitioning is not None or len(node.UpstreamLinks) > 1 or len(node.DownstreamLinks) > 1
            or (node.NodeModel is not None and node.NodeModel.GetType().FullName not in passes_flow_on))

def splits_flow_unstated(node):
    return (node.NodeModel is not None and node.NodeModel.GetType().FullName in passes_flow_on
            and (node.FlowPartitioning is not None or len(node.DownstreamLinks) > 1))

for node in network.Nodes:
    if node.Deactivated:
        if matters_when_off(node):
            result.append(['node off', node.Name])
    elif splits_flow_unstated(node):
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

plugins = %s
has_tables = dict((name, tables) for name, tables in plugins)

def reaches_tables(usage):
    if usage.ReflectedItem is None or usage.ReflectedItem.TargetObject is None:
        return False
    target = usage.ReflectedItem.TargetObject
    if target not in tabled:
        return False
    kind = target.GetType()
    if kind.FullName not in has_tables:
        return True
    members = [] if usage.ReflectedItem.Member is None else kind.GetMember(usage.ReflectedItem.Member.Name)
    return has_tables[kind.FullName] and len(members) > 0 and members[0].IsDefined(InputAttribute, True)

for group in network.DataManager.DataGroups:
    item = group.GetInputSetItem(input_set)
    data = [] if item is None else list(item.DataSource.Data)
    for detail in group.DataDetails:
        if not any(reaches_tables(usage) for usage in detail.Usages):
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

# Lists the names of the project's scenarios, in order
SCENARIOS_SCRIPT = '''
result = [s.ScenarioName for s in scenario.RiverSystemProject.GetRSScenarios()]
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
