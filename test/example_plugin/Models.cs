using System;
using System.Linq;
using RiverSystem;
using RiverSystem.Catchments.Models;
using RiverSystem.Constituents;
using RiverSystem.Constituents.Providers;
using TIME.Core;
using TIME.Core.Metadata;
using TIME.Models;
using TIME.ScenarioManagement;

namespace Example.Plugins
{
    /// <summary>A runoff model that gives a tenth of the rain in P as runoff. E is only there to be exported.</summary>
    [Serializable, Aka("Example wet plain")]
    public class WetPlainModel : RainfallRunoffModel
    {
        [Input] public double P { get; set; }

        [Input] public double E { get; set; }

        public override double MassBalance => 0;

        public override void initStoresFull()
        {
        }

        public override void runTimeStep()
        {
            runoff = 0.1 * P;
            baseflow = 0;
        }
    }

    /// <summary>Link routing that passes the flow on in the same time step, unchanged.</summary>
    [Serializable, Aka("Example slow reach")]
    public class SlowReachRouting : AbstractLumpedFlowRouting
    {
        protected override void lumpedRouting()
        {
            Outflow = Inflow + LateralInflow + LateralInflowAppliedDownstream;
            Storage = 0;
        }
    }

    /// <summary>
    /// How constituents move through a link with that routing: as with Source's straight through routing.
    /// Source won't run a project that has constituents without this and the next class for each type of routing.
    /// </summary>
    [WorksWith(typeof(SlowReachRouting))]
    public class SlowReachConstituentProvider : LinkConstituentProvider
    {
        public SlowReachConstituentProvider(IConstituentsManagement management, ElementConstituentsData element,
            SystemConstituentsConfiguration configuration) : base(management, element, configuration)
        {
        }
    }

    [WorksWith(typeof(SlowReachRouting))]
    public class SlowReachConstituentOutput : LinkConstituentOutput
    {
    }

    /// <summary>
    /// A model on a link that takes a tenth of the flow. A plugin's model runs before or after a whole time
    /// step, not in it, so it takes a tenth of what left the link in the step before, as the link's flux.
    /// Of Source's own routing, only storage routing uses that flux.
    /// </summary>
    [Serializable, Aka("Example leak")]
    public class Leak : IPluginRunStart<RiverSystemScenario>, IPluginBeforeStep<RiverSystemScenario>,
        IPluginRunEnd<RiverSystemScenario>
    {
        [NonSerialized] private Link link;
        private double flux;

        public int id { get; set; }

        /// <summary>Taken as well as the tenth, m3/s. A time series can be put on it.</summary>
        [Input] public double Extra { get; set; }

        public void ScenarioRunStart(RiverSystemScenario scenario)
        {
            link = scenario.Network.Links.OfType<Link>().First(l => l.PluginDataModels.Contains(this));
            flux = link.TimeSeriesFlux;
        }

        public void ScenarioBeforeStep(RiverSystemScenario scenario, DateTime step)
        {
            link.TimeSeriesFlux = flux + 0.1 * link.DownstreamFlow + Extra;
        }

        public void ScenarioRunEnd(RiverSystemScenario scenario)
        {
            link.TimeSeriesFlux = flux;
        }
    }

    /// <summary>
    /// A constituent filter that says it holds back a tenth of the quick flow, through the interface that Source
    /// has for that. In an ordinary run of Source 6.10, the filter ran but Source didn't ask it for the change.
    /// </summary>
    [Serializable, Aka("Example wetland")]
    public class Wetland : BaseFilteringModel, IConstituentFilterModelFlowModifier
    {
        public double QuickflowChange { get; private set; }

        public double SlowflowChange => 0;

        public override double MassBalance => 0;

        public override void runTimeStep(DateTime now, double theTimeStepInSeconds)
        {
            quickflowConstituentOut = quickflowConstituentIn;
            slowflowConstituentOut = slowflowConstituentIn;
            QuickflowChange = -0.1 * quickflowIn;
        }
    }
}
