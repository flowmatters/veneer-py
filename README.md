# veneer-py
Python module to support scripting eWater Source models through the Veneer (RESTful HTTP) plugin

## Installation

You'll need Python 3, a compatible version of eWater Source along with the [Veneer plugin](https://github.com/flowmatters/veneer) and veneer-py.

I expect most users of veneer-py will install [Anaconda Python](https://www.continuum.io/downloads). Anaconda will provide most of the analytics libraries you're likely to want, along with the Jupyter Notebook system. Install the most recent version of Anaconda Python with Python 3 (NOT Python 2).

Instructions for installing Veneer can be found on [its homepage](https://github.com/flowmatters/veneer). Download  the most recent [Veneer release](https://github.com/flowmatters/Veneer/releases) that is compatible with your version of eWater Source. Note that certain veneer-py features may not work with older versions of Source/Veneer.

veneer-py can be installed using `pip` from an Anaconda command prompt:

```
pip install https://github.com/flowmatters/veneer-py/archive/master.zip
```

At this stage we haven't tagged releases so you just install from the latest version.

To upgrade, uninstall the one you've got, then install again

```
pip uninstall -y veneer-py
pip install https://github.com/flowmatters/veneer-py/archive/master.zip
```

Alternatively, clone the git repository and do a develop install to allow you to easily modify the veneer-py code as you use it.

```
python setup.py develop
```

## Getting started

**New to Veneer?** [SETUP.md](SETUP.md) walks through the full setup: installing the Veneer plugin, installing veneer-py, creating the Veneer command line and starting instances with `veneer.manage.start`.

1. Install the Veneer plugin for Source as per its [instructions](https://github.com/flowmatters/veneer).
2. Start Source, load a project and then start the Veneer service from within Source.
3. Within Python (eg within a notebook), initialise a Veneer client object and run a query. For example

```python
from veneer import Veneer
v = Veneer()    # uses default port number of 9876
# Alternatively, for a different port
# v = Veneer(port=9876)

network = v.network()   # Returns a GeoJSON coverage representing the Source network
nodes = network['features'].find_by_feature_type('node')
node_names = nodes._unique_values('name')
print(node_names)
```

## Exploring the system

Most of the key functions of the Veneer object have docstrings and you are encouraged to explore these. Using IPython or the Jupyter Notebook gives you tab key completion, so, for example, you can type

```
v.r
```

Hit `tab` and see a list of methods starting with `r`.

To get help on a specific command, put a `?` after the full method name, such as

```
v.retrieve_multiple_time_series?
```

## Export for Ockwa

`veneer.bundle` writes a model's network, runoff and routing configuration, input time series and run period to one zip file that Ockwa can import:

```
python -m veneer.bundle --project ExampleProject.rsproj --veneer-exe FlowMatters.Source.VeneerCmd.exe --out ExampleProject.zip
```

* `--scenario "Scenario 1"` chooses the scenario to export, with `--project`. If the project has more than one, you must choose: the export stops and lists them if you don't, or if there is none of that name.
* `--with-results` also runs the model and includes the daily flow of each link, for checking the imported model. It needs a daily model set to run as a single analysis.
* `--port 9876`, in place of `--project` and `--veneer-exe`, exports the scenario open in Source, with Veneer running and scripts allowed. It changes nothing in the open project. `--with-results` isn't available, because it would change what the project records and clear its runs.
* `--model-name` names the model. The default is the project file's name.
* `--out` can name an existing zip file, which is replaced once the export succeeds. The export stops, before starting Source, if it names the project itself, any other `.rsproj` file, or a file that isn't a zip.

The command says which scenario it exported.

With `--project`, the command opens the project, changes it in memory only and closes it without saving. That includes switching off any automatic saving of results, so `--with-results` leaves no files beside the project, unless a plugin saves some of its own.

If the export can't be complete, it stops with the reason. The reasons are listed below. What it leaves out or can't tell, but doesn't stop for, is a warning.

**Warnings.** The command shows them, and they are in the zip, as `warnings` in `run_config.json`. That is always a list, empty if there are none, of `{"code": "...", "message": "...", "items": ["...", ...]}`. The items are the names the message is about. A name that holds a file path is cut to the file's name, or left out. If several names become the same one, it is there once, with how many: `rain.csv (2 of this name)`. A name has at most 1,000 characters: a longer one is cut, and ends in `...`. A list of more than 10,000 names is left empty, and the message then ends with how many there are. So are the longest lists if `run_config.json` would be larger than 4,000,000 bytes. The names in `settings_not_exported` are never cut or left out, as whatever reads the export needs them: if they don't fit, the export stops. Each code is there at most once:

| Code | Items | Meaning |
|---|---|---|
| `unrecognised_plugins` | types of model, each with its plugin | a plugin that isn't part of Source has added a model to the scenario, or adds one to every project it is loaded with. The export can't tell what it changes, so the flows in Ockwa may differ from Source. With `--with-results`, the flows include what the plugin did in the run |
| `plugins_on_links` | links | a plugin has put a model on these links, or they are of a plugin's own type, which can change the link during a run. It isn't exported, so the flows in these links and downstream may differ from Source |
| `plugins_on_catchments` | catchments | the same for catchments and the functional units in them, whose flow the plugin can change |
| `plugin_types_on_elements` | types of model | the plugin models on those links and catchments, and any plugin's own types of link, catchment or functional unit |
| `plugin_inputs` | time series and functions | used by a plugin's model, so not exported |
| `constituent_filters` | types of model | the constituent filters in the project. None is of the kind that Source lets change the flow. Their settings aren't exported. Source's own `PassThroughFilter`, which does nothing, isn't listed |
| `plugin_constituent_models` | types of model | constituent models from a plugin: generation, filter or in-stream models. The export can't tell whether they change the flow, so the flows may differ from Source |
| `in_stream_models_unread` | types of data | the export can't read the in-stream constituent models in these in this version of Source, so it can't tell whether any is from a plugin |
| `settings_not_exported` | types of model | models from a plugin whose type has a name that the export can't use, so none of their settings are exported. The elements that have them are still in the tables of models. A name can be used if it has at most 150 characters and is made of ordinary names with a `.` between them. An ordinary name has letters without accents, digits and `_`, and doesn't start with a digit. So a type nested in another, `Outer+Inner`, or a generic one can't be used |
| `private_settings` | types of model | models from a plugin with a setting that holds a file path or your user name. `(left out: private)` is in the place of each such value |
| `unlisted_settings` | time series and functions | on a plugin's runoff or routing model, but on a setting that isn't an input or parameter, or on a model in `settings_not_exported`. Not exported |
| `runoff_at_link_start` | links | the project is set to add the runoff from each catchment at the start of its link, not at the end, and the export can't state that for the routing of these links: any but storage, straight through, lag or Laurenson lag routing. The flows in these links and downstream may differ from Source |
| `constituent_attachments` | time series and functions | used by constituent models, so not exported |
| `possible_leftovers` | time series and functions | on models that aren't in the network. Probably left over from models that have been replaced, but a plugin's model might use them. Not exported |
| `leftovers` | time series and functions | left over from models that have been replaced. No effect, so not exported |
| `gauge_observations` | gauges | observed flow on a gauge that doesn't adjust flow. No effect, so not exported |
| `ignored_input_set_data` | data sources | data for an input set that Source ignores in a run. See Input sets below |
| `matched_by_position` | data sources | reloaded from a file in which some series now have another name, so check that the columns are the right ones |
| `not_a_single_run` | the analysis | the project is set to run as another kind of analysis, which the export doesn't describe |

It also stops if it would include a file path or your user name, including a path turned into a name, such as `C_Users_me_rain_csv`. Rename the data source in Source, then export again. Only the values of a plugin's settings don't stop it: they are replaced, with a warning. Two things to know about this check:

* A data source, or a folder of them, named exactly like your login is refused, even if it is an ordinary word: with the login `sam`, a data source called `Sam`. Give it a longer name, such as `Sam Creek`. So is a name that ends with your login and looks like a path, with a single letter for the drive: `Zone_B_North_Sam`.
* Names that came from files in other folders, such as `D_models_rain_csv`, are not recognised, so check them yourself.

The exported values must be the ones a run in Source would use, so what happens when a run starts matters too. For example, storage routing treats an inflow bias within 0.001 of 0 as 0 and, if the bias isn't that small, a routing power within 0.001 of 1 as 1, so those values are exported.

**Data sources set to reload their file on each run (Reload on Run).** With `--project`, the ones the export needs are reloaded from their files first, as a run does, and the command says which. The files must be where the project expects them. It stops if a file is missing, can't be read, no longer has the series the project uses or doesn't cover the period of the run, or if the series come from another scenario instead of a file. With `--port`, the open project is left alone and the export stops. Either reload the data source in Source and turn off Reload on Run for it, or save the project, close Source and use `--project`. Saving keeps every change you have made since opening the project, and nothing from the export. Series that the model doesn't use, and kinds of data source that Source never reloads, don't matter.

**Other changes at the start of a run.** The export stops, and says what to do, if:

* the current input set, or one it inherits from, holds changes to the model, typed in or read from a file, or its file is missing or can't be read;
* the run starts from a snapshot;
* the scenario is set up for river operations;
* a catchment has a catchment model, or a link a model added to it, that is part of Source itself. The message says so;
* a link with storage routing has an active groundwater model, including Source's own. It moves water between the link and the groundwater, which changes the flow. Groundwater models that a run doesn't use don't matter.

A plugin's model on a catchment, on a link or on the scenario as a whole gives a warning instead, unless it is the active groundwater model of a link with storage routing. A link, catchment or functional unit whose own type is a plugin's gives the same warnings. A model counts as Source's own if its file is in Source's folder and names the same company as Source's main file.

**Input sets.** The export uses the project's current input set. It stops if:

* a data source the model uses has no data for that input set or, if it inherits from others, for the topmost of them. Source uses only the data of the topmost input set. Data that a set below it has of its own are ignored in a run, so the export ignores them too, with a warning;
* the data can't be told apart by name: two input sets have the same name, or names that differ only in characters such as `#` or `:`, or every input set of the data in use is also given to other data in the same data source;
* Veneer and Source don't list the same data sources. Close and reopen the project, then try again.

**Parts of the model the export can't describe.** It stops if:

* the scenario is empty, or has no subcatchments. Ockwa imports catchment models only;
* a gauge adjusts flow to match observations (its unaccounted difference is on). Observations on any other gauge are left out, with a warning;
* a time series or function is on something the export doesn't cover, such as a node or a catchment's area (one on a constituent model, or on a plugin's model of a catchment, a link or the whole scenario, gives a warning instead, but one left on an in-stream constituent model that has been replaced stops the export), or on a property that isn't an input or parameter of its runoff or routing model (if that model is a plugin's, that gives a warning instead);
* several time series, or several functions, are on one property;
* the project is set to add the runoff from each catchment at the start of its link, not at the end, and a link has lag routing or Laurenson lag routing. You can set the project to add the runoff at the end instead, unless other links have another kind of routing, such as Muskingum: Source would lose their runoff. Links with other kinds of routing don't stop the export, but give a warning. Those with storage routing or straight through routing do neither;
* a link is deactivated. So is a node, if that changes the flow: a storage, for example, or a node where links join;
* a confluence or a gauge also splits flow, or has more than one link downstream;
* a link with storage routing uses the analytical solution, a piecewise table of travel times, or losses and gains that depend on the flow;
* a link with storage routing has a rating curve with dead storage, or a rating curve together with rain or evaporation on the link. Any other rating curve doesn't matter;
* a link with lag routing holds water at the start of the run;
* a functional unit is switched off, or two catchments are on the same link, where Source runs only one of them;
* a time series on a runoff model, a link or its routing has a shorter time step than the run, or one that can't be compared with the run's, such as an irregular one. Source aggregates a shorter one, or won't run the project if no aggregation method is set for it. Use a series with the time step of the run instead. Series on an ordinary gauge, left over from models that have been replaced, or on a plugin's model but not exported, don't stop the export;
* a constituent filter can change the flow. None of the filters in Source 6.10 can, but a plugin's might. The message names the filter and the first few places it is in. Other constituent models don't stop the export;
* two catchments, or two functional units of a catchment, have the same name.

**Input time series.** It stops if a series is empty, if two series of a data source have the same name, or names that differ only in characters such as `#` or `:`, or if Source runs with a different column of the data from the one of that name.

**Results (`--with-results`).** It stops if the project isn't set to a single run with a daily time step, has no links, or has a link with the same name as another link or a node. It also stops if Source would still save files after the run, or if the run fails or doesn't give a flow for every link and day.

It also stops if Source or Veneer gives an incomplete answer, such as values for only some of the models. The message names what was asked for.

Don't change the open project during an export with `--port`. The export stops if an element or the type of its model changes while its tables are written, but it can't notice every change, such as a new value of a parameter.

Source can keep the time series and functions of a runoff, routing, constituent generation or constituent filter model that has since been replaced. They have no effect on the model, so they are left out, with a warning.

## Starting Source from another program

`veneer.manage.start` suits scripts and notebooks. For a program with a window or commands of its own, two modules (Windows only) open a project without the user opening Source:

```python
from veneer.source_install import find_installs, make_merged_copy, read_project
from veneer.source_process import scenario_argument, start_source

project = read_project('ExampleProject.rsproj')     # the version it was saved in, its scenarios and plugins
source = find_installs()[0]                         # or the one that suits project.version
copy = make_merged_copy(source.path, veneer_folder, folder_for_copies)
try:
    process = start_source(copy.exe, project.path, version=source.version,
                           scenario=scenario_argument('Scenario 1', project.scenarios))
    try:
        process.wait()          # no time limit. process.stop() in another thread ends it
        v = process.client()
    finally:
        process.stop()
finally:
    copy.close()
```

* `veneer_folder` holds a build of Veneer for that version of Source, with its command line program.
* The merged copy is temporary, about 400 MB, and links to Source's subfolders where it can. Making it doesn't change Source's own folder, but a program that writes to a linked folder in the copy writes to Source's. Call `remove_leftover_copies(folder_for_copies)` when your program starts, to clear up after one that was killed.
* The project is opened where it is, and VeneerCmd runs with scripts allowed, on this computer only. It ends when your program does, even if that is killed.
* If Source can't open the project, `wait` raises `SourceStartError` with the reason. Nothing is printed.

## Documentation and Training

Reference docs are at [https://flowmatters.github.io/veneer-py](https://flowmatters.github.io/veneer-py).

Training notebooks and sample data are at [doc/training](doc/training). Various short examples are at [doc/examples](doc/examples).

## Contributions

... Are most welcome... We'll formalise contributor guidelines in the future.
