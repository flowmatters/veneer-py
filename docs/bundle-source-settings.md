# Source settings and the Ockwa export

`veneer.bundle` must export the values a run in Source would use, or stop. This table lists the settings saved in a Source project that needed a decision: whether each is exported, stops the export, gives a warning, or has no effect on flow.

**Use it to check the next Source version.** It was made from Source 6.10, from its persistence mappings (`.hbm.xml`) and by reading what its classes do in a run. Compare the saved properties of these classes in the new version with this list, and look into any that are new or behave differently. For 5.30 and 5.50, only the export of an ordinary project was checked.

**What it covers.** Confluence and gauge nodes; links with storage, straight through or lag routing; catchments and functional units; the runoff models SimHyd, GR4J, Sacramento, AWBM, SURM and observed runoff; and the scenario options and input data a run reads. For other types of node the export gives the type, but not all the settings.

Saved properties that aren't listed are exported as they are, are part of a setting below, or are only identifiers, display, log and result file settings, or settings of constituents or orders.

"Refused" means the export stops and names the element. `UNSTATED_SCRIPT` and `START_CHANGES_SCRIPT` in `veneer/bundle_scripts.py` find most of these.

A warning is logged, and is in `run_config.json`. `WARNINGS` in `veneer/bundle.py` has them all.

**Version of the format.** `schema_version` in `manifest.json` is 2.1.0. Compared with 2.0.0, plugins' models on links and catchments, constituent models and some settings of plugins' models give a warning instead of stopping the export, so a type of model in `settings_not_exported` has no tables of its own. An export of 2.1.0 has no constituent filter that changes the flow. In 2.0.0 that wasn't checked. The warnings keep to limits: at most 100, with 10,000 names in each, 1,000 characters in a name or message, and 4,000,000 bytes in all of `run_config.json`. If the names in `settings_not_exported` don't fit in these, the export stops.

## Links

| Property | Decision | Reason |
|---|---|---|
| `Deactivated` | refused | flow isn't routed, and the runoff from the catchment is lost |
| `FlowVsLossGainTable` | refused if any loss or gain isn't 0 | only storage routing uses it |
| `RatingCurveLibrary` | refused with dead storage, or with widths and rain or evaporation | only storage routing uses it. Otherwise no effect |
| `Evaporation`, `RainFall`, `TimeSeriesFlux` | exported | the first two have no effect without a rating curve |
| `GroundWaterActive`, `GroundWaterModels` | refused if active with storage routing | moves water in or out of the link. Otherwise no effect |
| `PluginDataModels` | a warning for a plugin's model, which isn't exported; refused if the model is part of Source itself | can change the link during a run. What a plugin's does isn't known. Source 6.10 has no model of its own for this. Series and functions that a plugin's model uses, or might, are left out with a warning |
| The type of the link itself | a warning if it is a plugin's | as `PluginDataModels`. A leftover series or function that it might use stops the export |
| `NumberOfDivisions` | exported | lag routing sets its own; straight through routing doesn't use it |
| `TravelTime` | no effect | worked out again when a run starts |
| `RoutingOrdering`, `Elevation` | no effect | orders; water levels |

## Routing

| Property | Decision | Reason |
|---|---|---|
| Storage routing: `UseAnalyticalSolution` | refused | a different calculation, which ignores runoff |
| Storage routing: `IsGeneric`, `Piecewises` | refused if `IsGeneric` is off | a run then uses the table of travel times |
| Storage routing: `InflowBias`, `RoutingPower` | exported as a run rounds them | a bias within 0.001 of 0 becomes 0; if it isn't, a power within 0.001 of 1 becomes 1 |
| Storage routing: `InitFlow`, `InitStorage`, `IsInitFlow` | exported | with `IsInitFlow` on and `InitFlow` 0, a run still uses `InitStorage` |
| Storage routing: `AverageRegFlow`, `TriangularWeir` | no effect | travel time for orders; only for the reach of a weir |
| Lag routing: `InitialStorage` | refused if the lag is at least half a time step | the water flows out in the run. A shorter lag is rounded to 0, and the water stays |
| Lag routing: `lag` | no effect | worked out from `LagTimeInSeconds`, which is exported |

## Runoff and routing models from a plugin

| Setting | Decision | Reason |
|---|---|---|
| Inputs and parameters | exported | what the plugin does with them isn't known |
| One that holds a file path or a user name | the value is replaced by `(left out: private)`, with a warning | plugins often have settings for files. On a model of Source's own, or on the link itself, it stops the export |
| All those of a type with a name that can't be used | left out, with a warning that names the type | each type has files named after it, and Source is asked about it by name, which it can't answer for a nested type (`Outer+Inner`) or a generic one. Such a type of Source's own stops the export |
| A series or function on anything else of the model | left out, with a warning | only inputs and parameters are in the tables. On a model of Source's own, or on the link itself, it is refused |

The first three are the same for a plugin's constituent models.

## Nodes

| Property | Decision | Reason |
|---|---|---|
| `Deactivated` | refused if it changes flow | skips the node's model. A confluence or gauge with at most one link in and one out passes on the same flow either way |
| `_flowPartitioning`, `_downstreamLinks` | refused on a confluence or gauge that splits flow or has more than one link downstream | the network shows only the type of the node's model. A plain splitter is shown as one |
| Confluence: `ConfluenceOrdering` | no effect | shares orders between branches |
| Gauge: `UnaccountedDifferenceMode` | refused if on | changes flow to match the observations |
| Gauge: `GaugingFlow` | left out, with a warning if it is a time series | not used while that mode is off |
| Gauge: `ForecastModel`, `RatingCurveLibrary` | no effect | river operations, which are refused; water levels |

## Catchments and functional units

| Property | Decision | Reason |
|---|---|---|
| Catchment: `_link` | exported; a second catchment on one link refused | a run uses only the first. A catchment without a link isn't run, and the network shows it has none |
| Catchment: `CatchmentModels` | as `PluginDataModels` of a link | can change the flow from the catchment |
| The type of the catchment, or of a functional unit | as the type of a link | can change the flow from the catchment |
| Catchment: `AreaCharacteristic` | no effect | a run uses the areas of the functional units |
| Functional unit: `isActive` | refused if off, unless the area is 0 | it isn't run, so gives no runoff |
| Functional unit: `FunctionalUnitDamCharacteristic` | no effect | a run doesn't read it |
| AWBM: `_A1`, `_A2` | exported | the third area is worked out from them |
| SURM: `fieldCapacityFraction` | exported | limited when it is set, not in a run |

## Constituents

| Property | Decision | Reason |
|---|---|---|
| `FilterModel` | refused if its type has the interface `IConstituentFilterModelFlowModifier`; otherwise a warning with the type | that interface is meant for changing quick and slow flow. In a run of Source 6.10 with such a filter, Source didn't read either change and no flow changed, but that may differ with other settings, so it is still refused. None of Source's own filters has it. Source's own `PassThroughFilter`, which it starts with and which does nothing, isn't listed. `MODEL_FACTS_SCRIPT` looks at every filter, and the export stops if it can't. **Check that a new version still has the interface under this name** |
| `GenerationModel`, `ProcessingModels` | exported, for generation and for in-stream models on links; a warning too for a plugin's | no effect on flow, but what a plugin's does isn't known. A warning if a version of Source has other names for `Data` or `ProcessingModels` |
| Series and functions on these models, or on `ConstituentPlayedValues` | left out with a warning | no effect on flow. So are those of a generation or filter model that has been replaced. Those of an in-stream model that isn't found in the project stop the export, as Source keeps copies of these elsewhere |
| `ConstituentSources` | exported, however many there are | the table of generation models has a row for each |

## Scenario

| Property | Decision | Reason |
|---|---|---|
| `RunOffAtEnd` | exported. If off, refused with lag or Laurenson lag routing, and a warning for links with any other routing whose tables can't state it | where runoff enters the link. The value on each link isn't saved, and is set only when a run starts |
| `SelectedInputSet` | exported; refused if it holds changes to the model | a run applies the changes. It uses the data of the topmost input set |
| `SnapshotRunningConfiguration`, `SnapshotContainer` | refused if the run starts from a snapshot | taking snapshots only records |
| `_operationsMaster`, `OperationsForecastManager` | refused if river operations are on | can replace inputs |
| `PluginDataModels`, and `RuntimePluginDataModels`, which isn't saved | a warning if a model isn't part of Source itself | what it changes in a run isn't known. `PLUGIN_MODELS_SCRIPT` lists Source's own, and `ConstituentTotaliser`, a plugin that comes with Source and only adds up constituents. Series and functions that such a model uses, or might, are left out with a warning |
| `NumberOfRuns` | no effect | only for analyses of several runs |
| `RunSeparateNetworksInParallel`, `ProcessCatchmentsInParallel`, `ProcessWaterUserOrdersInParallel` | no effect | same calculations |
| `StorageStrategy`, `WeirStrategy` | no effect | storages and weirs only |
| Mass balance `ToleranceLimit`; assurance `Entries`, `IsEnabled` | no effect | only checks, though a rule can stop a run |
| `UseLegacyDateRanges` | no effect without functions | the export names the functions |
| `ExecutionOrderRules` | no effect | upstream still runs before downstream |
| `LateralLinks`, `ConveyanceLinks`, `WetlandConfiguration` | no effect | only for licensing and wetland nodes |
| `_waterAccountingModel`, `ConstraintManager`, `TradeManager`, `NewOwnershipManager`, `OrderingConfiguration`, `FlowManagerContainer` | no effect | orders, ownership and extraction, which confluences and gauges don't have |

## Input data

| Property | Decision | Reason |
|---|---|---|
| `AggregationMethod` | refused if a series on a runoff model, link or routing has a shorter time step than the run, or one that can't be compared with it | Source aggregates a shorter one, or won't run the project if no method is set. On an ordinary gauge, or left over from a replaced model, it has no effect on flow. On a plugin's model, one that isn't exported gives a warning only. Source still won't run the project if no method is set |
| `ReloadOnRun` | reloaded first with `--project`; refused with `--port` | a run reads the file again |
