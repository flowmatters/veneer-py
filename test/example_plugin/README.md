# Example plugin

A small plugin for Source, to check `veneer.bundle` against a real Source with models it doesn't know. The tests don't use it. It needs a licensed copy of Source on this computer, and was made with version 6.10.

| Class in `Example.Plugins` | What it is |
|---|---|
| `WetPlainModel` | a runoff model with the inputs `P` and `E`. Its runoff is a tenth of `P` |
| `SlowReachRouting` | link routing that passes the flow on unchanged. The two classes after it in `Models.cs` let Source move constituents through such a link |
| `Leak` | a model for a link's `PluginDataModels`, with the input `Extra`. It takes a tenth of the flow |
| `Wetland` | a constituent filter with the interface for changing the flow, so the export must refuse it |

Source 6.10 doesn't run what is in a link's `PluginDataModels`. For the leak to act, add the same object to the scenario's `PluginDataModels` too, which the export then also reports.

## Build

With the .NET 8 SDK, give the folder that holds Source:

    dotnet build ExamplePlugin.csproj -c Release -p:SourceFolder="<folder of Source>"

Source's files aren't copied. Don't commit or share the build, which is compiled against them: `bin` and `obj` are ignored by git.

## Use

Work on a copy of a project, and don't save over the original. In the script, `project` is the path of the copy, and `veneer_cmd` the path of `FlowMatters.Source.VeneerCmd.exe` in a folder that also holds the files of Source.

Set the plugin's models each time, as here, and export without closing the project. Copies saved with these models didn't open again in Source 6.10, even with the plugin loaded.

    from veneer.bundle import write_bundle
    from veneer.source_process import start_source

    source = start_source(veneer_cmd, project, plugins=['bin/Release/net8.0-windows/ExamplePlugin.dll'])
    try:
        source.wait()
        v = source.client()
        v.model.catchment.runoff.set_models('Example.Plugins.WetPlainModel')
        write_bundle(v, 'example.zip', 'Example', with_results=True, allow_changes_in_memory=True)
    finally:
        source.stop()
