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

* `--with-results` also runs the model and includes the daily flow of each link, for checking the imported model. It needs a daily model set to run as a single analysis.
* `--port 9876`, in place of `--project` and `--veneer-exe`, exports the project already open in Source, with Veneer running and scripts allowed. **This switches off Source's assurance rules in the open project**, so don't save the project afterwards unless you want that. `--with-results` isn't available, because it would change what the project records and clear its runs.
* `--model-name` names the model. The default is the project file's name.

With `--project`, the command opens the project, changes it in memory only and closes it without saving. That includes switching off any automatic saving of results, so `--with-results` leaves no files beside the project.

If the export can't be complete, it stops with the reason.

It also stops if it would include a file path or your user name, including a path turned into a name, such as `C_Users_me_rain_csv`. Rename the data source in Source, then export again. Two things to know about this check:

* A data source, or a folder of them, named exactly like your login is refused, even if it is an ordinary word: with the login `sam`, a data source called `Sam`. Give it a longer name, such as `Sam Creek`. So is a name that ends with your login and looks like a path, with a single letter for the drive: `Zone_B_North_Sam`.
* Names that came from files in other folders, such as `D_models_rain_csv`, are not recognised, so check them yourself.

The exported values must be the ones a run in Source would use, so what happens when a run starts matters too.

**Data sources set to reload their file on each run (Reload on Run).** With `--project`, the ones the export needs are reloaded from their files first, as a run does, and the command says which. The files must be where the project expects them. It stops if a file is missing, can't be read, no longer has the series the project uses or doesn't cover the period of the run, or if the series come from another scenario instead of a file. With `--port`, the open project is left alone and the export stops: reload the data source in Source and turn off Reload on Run for it, or close Source and use `--project`.

**Other changes at the start of a run.** The export stops, and says what to do, if:

* the current input set, or one it inherits from, holds changes to the model, typed in or read from a file, or its file is missing or can't be read;
* the run starts from a snapshot;
* the scenario is set up for river operations;
* a plugin that isn't part of Source itself acts during a run.

**Input sets.** The export uses the project's current input set. It stops if:

* a data source the model uses has no data for that input set, or for any it inherits from;
* the data can't be told apart by name: two input sets have names that differ only in characters such as `#` or `:`, or every input set of the data in use is also given to other data in the same data source;
* Veneer and Source don't list the same data sources. Close and reopen the project, then try again.

Source can keep the time series and functions of a runoff or routing model that has since been replaced. They have no effect on the model, so they are left out, with a warning.

## Documentation and Training

Reference docs are at [https://flowmatters.github.io/veneer-py](https://flowmatters.github.io/veneer-py).

Training notebooks and sample data are at [doc/training](doc/training). Various short examples are at [doc/examples](doc/examples).

## Contributions

... Are most welcome... We'll formalise contributor guidelines in the future.
