import io
import json
import os
import tempfile
import threading
from collections import deque
from datetime import datetime
from typing import DefaultDict
import pandas as pd
from veneer.actions import get_big_data_source
import veneer
from veneer.general import parse_veneer_date
from string import Template
import argparse
import logging

from veneer.manage import VENEER_EXE_FN, create_command_line, kill_all_now
import veneer.manage as manage
import veneer.recorder_batching as rb
logger = logging.getLogger(__name__)

# Lines that legacy VeneerCmd builds print when the server thread dies mid-run (eg when a
# simulation is asked to run outside the period covered by its input data). The process then
# blocks on Console.ReadLine, so without intervention the conversion hangs indefinitely.
VENEER_CRASH_MARKERS = (
    'Failure on Port',
    'Press Enter to continue',
)

# Seconds to wait for Veneer to load a project (manage.start's own default is 600 s, which large
# models on old Source versions can exceed). Override with --startuptimeout or "startuptimeout"
# in the config file; 0 waits indefinitely.
DEFAULT_STARTUP_TIMEOUT = 3600.0

class SimulationFailedError(RuntimeError):
    '''A Source simulation, run as part of extracting results, did not complete.

    The message carries the requested time period, any input data that does not cover that
    period and any Veneer crash output that was captured, so that the cause can be identified
    from the conversion log alone. The same details are attributes: start, end (as requested),
    batch (index of the failed recorder batch) and period_issues (from period_coverage_issues,
    empty if every input covers the period, None if that could not be checked).'''
    def __init__(self,msg,start=None,end=None,batch=None,period_issues=None):
        super().__init__(msg)
        self.start = start
        self.end = end
        self.batch = batch
        self.period_issues = period_issues

# Written to the extraction folder: the period the results were run for, and how it was chosen
RUN_PERIOD_FN = 'run_period.json'
# Written to the extraction folder: which recorder groups each run (batch) records
RECORDER_BATCHES_FN = 'recorder_batches.json'
# Results retrieval: requests made at once
DEFAULT_RETRIEVAL_THREADS = 8
# Veneer protocol from which results are retrieved in bulk and concurrently. Older builds (eg
# 20220601) can return the wrong series when requests overlap.
CONCURRENT_RETRIEVAL_PROTOCOL = 20261104
# Memory assumed for the loaded model when Veneer's can't be measured (eg connecting by --port)
DEFAULT_MODEL_MEMORY_GB = 32

def _parse_run_date(txt):
    '''Parse a run start/end date as passed to run_model (dd/mm/yyyy) or as given on the
    command line (yyyy/mm/dd). Returns None for None.'''
    if txt is None:
        return None
    if hasattr(txt, 'strftime'):
        return datetime(txt.year, txt.month, txt.day)
    for fmt in ('%d/%m/%Y', '%Y/%m/%d', '%Y-%m-%d'):
        try:
            return datetime.strptime(txt, fmt)
        except ValueError:
            continue
    raise ValueError(f'Unrecognised date: {txt!r}')

def _parse_summary_date(txt):
    if not txt:
        return None
    try:
        return parse_veneer_date(txt)
    except (ValueError, TypeError):
        pass
    try:
        return pd.Timestamp(txt).to_pydatetime()
    except (ValueError, TypeError):
        return None

def _coverage_end(end, timestep):
    '''The last day a series with its last value at `end` covers: the end of that month (or
    year) for monthly (or annual) data, which is dated by the first day of its period.'''
    step = (timestep or '').lower()
    if 'month' in step:
        return (pd.Timestamp(end) + pd.offsets.MonthEnd(0)).to_pydatetime()
    if 'annual' in step or 'year' in step:
        return (pd.Timestamp(end) + pd.offsets.YearEnd(0)).to_pydatetime()
    return end

def _iterate_data_source_series(data_sources):
    '''Yield (data source, input set item, series name, start, end) for each time series in a
    /dataSources summary, skipping entries without parseable dates. end is the last day the
    series covers (see _coverage_end).'''
    for ds in data_sources or []:
        for item in ds.get('Items') or []:
            for detail in item.get('Details') or []:
                ts = detail.get('TimeSeries') or {}
                start = _parse_summary_date(ts.get('StartDate'))
                end = _parse_summary_date(ts.get('EndDate'))
                if start is None or end is None:
                    continue
                end = _coverage_end(end, ts.get('TimeStep'))
                yield ds.get('Name'), item.get('Name'), detail.get('Name'), start, end

def period_coverage_issues(data_sources, start, end):
    '''Time series in data_sources (a /dataSources summary) that do not cover start..end.

    start and end are datetimes (either may be None, meaning unconstrained). Returns a list of
    dicts with data_source, input_set, series, start and end.

    Not every data source is necessarily used by the model, so an issue here is a strong hint,
    not proof, that the requested period is the problem.'''
    issues = []
    for ds_name, input_set, series, s, e in _iterate_data_source_series(data_sources):
        if (start is not None and s.date() > start.date()) or (end is not None and e.date() < end.date()):
            issues.append(dict(data_source=ds_name, input_set=input_set, series=series, start=s, end=e))
    return issues

def common_data_period(data_sources):
    '''(latest start, earliest end) across every time series in data_sources, or (None, None).'''
    starts, ends = [], []
    for _, _, _, s, e in _iterate_data_source_series(data_sources):
        starts.append(s)
        ends.append(e)
    if not starts:
        return None, None
    return max(starts), min(ends)

def narrowed_time_period(data_sources, start, end):
    '''The part of start..end (datetimes) that every input time series covers, as (start, end),
    or None if that is the whole of start..end, empty, or unknown.'''
    data_start, data_end = common_data_period(data_sources)
    if data_start is None or start is None or end is None:
        return None
    new_start, new_end = max(start, data_start), min(end, data_end)
    if new_start > new_end or (new_start, new_end) == (start, end):
        return None
    return new_start, new_end

def describe_coverage_issues(issues, data_sources=None, max_series=5):
    '''Human readable summary of period_coverage_issues, grouped by data source.'''
    if not issues:
        return ''
    by_source = {}
    for issue in issues:
        by_source.setdefault(issue['data_source'], []).append(issue)
    lines = [f'{len(issues)} input time series do not cover the requested time period:']
    for ds_name, ds_issues in by_source.items():
        latest_start = max(i['start'] for i in ds_issues)
        earliest_end = min(i['end'] for i in ds_issues)
        lines.append(f'  * {ds_name}: {len(ds_issues)} series, '
                     f'covering at most {latest_start:%Y/%m/%d} to {earliest_end:%Y/%m/%d}')
        for i in ds_issues[:max_series]:
            lines.append(f'      - {i["series"]} ({i["start"]:%Y/%m/%d} to {i["end"]:%Y/%m/%d})')
        if len(ds_issues) > max_series:
            lines.append(f'      - ... and {len(ds_issues) - max_series} more')
    if data_sources is not None:
        s, e = common_data_period(data_sources)
        if s is not None and s <= e:
            lines.append(f'  All data sources together cover {s:%Y/%m/%d} to {e:%Y/%m/%d}; '
                         f'consider --timeperiod {s:%Y/%m/%d}-{e:%Y/%m/%d} '
                         '(or --autotimeperiod to narrow to it if the run fails)')
    return '\n'.join(lines)

def find_crash_marker(line):
    '''The VENEER_CRASH_MARKERS entry found in a line of Veneer output, or None.'''
    line = line.replace('\x00', '')
    for marker in VENEER_CRASH_MARKERS:
        if marker in line:
            return marker
    return None

class _VeneerCrashWatch(threading.Thread):
    '''Follow the captured output of a Veneer instance and kill the instance if it reports a
    crash (see VENEER_CRASH_MARKERS) or note if it exits unexpectedly.

    Killing the crashed instance turns an indefinite hang (the client waiting on a run that will
    never finish, the server waiting for Enter) into a connection error that the client reports.
    Findings are recorded in `state` ('crash' and/or 'exited') for inclusion in error messages.'''

    def __init__(self, log_path, pid, state, poll=5.0, kill=None, is_alive=None, context_lines=30):
        super().__init__(daemon=True, name=f'veneer-crash-watch-{pid}')
        self.log_path = log_path
        self.pid = pid
        self.state = state
        self.poll = poll
        self._kill = kill or (lambda: kill_all_now([pid]))
        self._is_alive = is_alive or self._pid_alive
        self._stopping = threading.Event()
        self._context = deque(maxlen=context_lines)

    def _pid_alive(self):
        import psutil
        try:
            return psutil.Process(self.pid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def stop(self):
        self._stopping.set()

    def run(self):
        pos = 0
        partial = ''
        while not self._stopping.wait(self.poll):
            try:
                with open(self.log_path, 'r', encoding='utf-8', errors='replace') as fp:
                    fp.seek(pos)
                    chunk = fp.read()
                    pos = fp.tell()
            except OSError:
                chunk = ''
            if chunk:
                lines = (partial + chunk).split('\n')
                partial = lines.pop()
                for line in lines:
                    line = line.replace('\x00', '').rstrip('\r')
                    if not line.strip():
                        continue
                    self._context.append(line)
                    if find_crash_marker(line):
                        self._on_crash(line)
                        return
            if self._stopping.is_set():
                return
            if not self._is_alive():
                self.state['exited'] = True
                self.state.setdefault('context', list(self._context))
                logger.error('Veneer process %s exited unexpectedly. Last output:\n%s',
                             self.pid, '\n'.join(self._context))
                return

    def _on_crash(self, line):
        self.state['crash'] = {'line': line, 'context': list(self._context)}
        logger.error('Veneer reported a failure (%r); killing process %s. Last output:\n%s',
                     line, self.pid, '\n'.join(self._context))
        try:
            self._kill()
        except Exception:
            logger.warning('Could not kill crashed Veneer process %s', self.pid, exc_info=True)


def _BEFORE_BATCH_NOP(slf,x,y):
    pass

STANDARD_SOURCE_ELEMENTS=[
    'Downstream Flow Volume',
    'Upstream Flow Volume'
]

STANDARD_SOURCE_VARIABLES=[
    'Outflow',
    'Quick Flow',
    'Slow Flow',
    'Total Flow'
]
# FU based variables whose recorders exclude the constituent series that also match them
FU_FLOW_VARIABLES=['Quick Flow','Slow Flow','Total Flow']

SOURCE_STORAGE_VARIABLES=[
    'Storage Volume',
    'Water Surface Area',
    'Water Surface Elevation',
    'Regulated Release Volume',
    'Orders',
    'Spill Volume',
    'Total Inflow Volume',
    'Total Outflow Volume'
]

CONSTITUENT_VARIABLES=[
    'Downstream Flow Mass',
    'Total Flow Mass',
    'Stored Concentration',
    'Stored Mass'
]

CONSTITUENT_VARIABLE_LABELS=[
    'network',
    'generation',
    'storage_concentration',
    'storage_mass'
]

CONSTITUENT_NAME_FN=[
    veneer.name_for_location,
    veneer.name_for_fu_and_sc,
    veneer.name_for_location,
    veneer.name_for_location
]

class SourceExtractor(object):
    def __init__(self,v,dest,results=None,climate_data_sources=['Climate Data'],progress=logger.info):
        self.v=v
        self.dest=dest
        self.current_dest=None
        self.results = results
        if self.results is None:
            self.results = os.path.join(self.dest,'Results')
        self.climate_data_sources = climate_data_sources
        self.progress=progress
        # Set by extract(): details of the Veneer instance (captured log path, any crash
        # detected), used to explain simulation failures.
        self.veneer_state = {}
        self._period_issues = None
        # Set by extract() (see _plan_batches): bytes each run may use, and the file of series
        # counts per recorder group for this model
        self.memory_budget = None
        self.recorder_costs_fn = None
        # Time series requested from Veneer at once when retrieving results
        self.retrieval_threads = DEFAULT_RETRIEVAL_THREADS

    def _ensure(self):
        if not os.path.exists(self.current_dest):
            os.makedirs(self.current_dest)

    def writeable(self,fn):
        self._ensure()
        return open(os.path.join(self.current_dest,fn),'w')

    def write_json(self,fn,data):
        json.dump(data,self.writeable(fn+'.json'))

    def write_csv(self,fn,df):
        self._ensure()
        fn = os.path.join(self.current_dest,fn+'.csv')+'.gz'
        df.to_csv(fn,compression='gzip')

    def _extract_structure(self):
        fus = set(self.v.model.catchment.get_functional_unit_types())
        constituents = self.v.model.get_constituents()
        constituent_sources = self.v.model.get_constituent_sources()
        assert len(constituent_sources)==1 # We don't use constituent source
        self.v.model._safe_run('scenario.Network.ResetAssuranceManager()')
        network = self.v.network()
        network_df = network.as_dataframe()

        fu_areas = self.v.retrieve_csv('/tables/fus')
        fu_areas = pd.read_csv(io.StringIO(fu_areas),index_col=0)

        self.write_json('constituents',constituents)
        self.write_json('fus',list(fus))
        self.writeable('network.json').write(network_df.to_json())
        self.write_csv('fu_areas',fu_areas)

    def _retrieve_input_timeseries(self,input_table,name_columns=['NetworkElement'],name_join=':'):
        result = pd.DataFrame()
        cols = set(input_table.columns) - set(name_columns)

        for _,row in input_table.iterrows():
            row_name = name_join.join([row[nc] for nc in name_columns])
            for col in cols:
                if pd.isna(row[col]) or not row[col]:
                    continue
                path = row[col]
                name = f'{row_name} {col}'
                path_components = path.split('/')
                data_source = path_components[2]
                input_set = path_components[3]
                item = path_components[4]
                time_series = self.v.data_source_item(data_source,item,input_set=input_set)
                result[name] = time_series[time_series.columns[0]]
        return result

    def _extract_runoff_configuration(self):
        self._extract_models_and_parameters('catchment.runoff','runoff_models','rr')

        self.progress('Getting climate data')
        climate = pd.DataFrame()
        for ds_name in self.climate_data_sources:
            ds = get_big_data_source(self.v,ds_name,self.data_sources,self.progress)
            climate = pd.concat([climate,ds],axis=1)

        self.write_csv('climate',climate)

    def _extract_models_and_parameters(self,path,model_fn,param_prefix,**kwargs):
        source = self.v.model
        for p in path.split('.'):
            source = getattr(source,p)
        models = source.model_table(**kwargs)
        params = source.tabulate_parameters(**kwargs)
        self.write_csv(model_fn,models)
        for model_type, table in params.items():
            self.write_csv('%s-%s'%(param_prefix,model_type),table)

        # Scalar values of inputs: used wherever Source has no time series attached to an input
        try:
            input_values = source.tabulate_input_values(**kwargs)
        except Exception as e:
            self.progress(f'Could not tabulate input values for {path}: {e}')
            return
        for model_type, table in input_values.items():
            if table is None or len(table.columns) <= len(source.name_columns):
                continue
            self.write_csv('%si-%s'%(param_prefix,model_type),table)

    def _extract_piecewise_routing_tables(self):
        piecewise_links = self.v.model.link.routing.get_param_values('link.Name if not i_0.FlowRouting.IsGeneric else None')
        piecewise_links = [p for p in piecewise_links if p is not None]
        res = {}
        for pl in piecewise_links:
            flows = self.v.model.link.routing.get_param_values('Piecewises.*IndexFlow',links=pl)
            travel_times = self.v.model.link.routing.get_param_values('Piecewises.*TravelTime',links=pl)
            df = pd.DataFrame({'IndexFlow':flows,'TravelTime':travel_times})
            res[pl] = df
            if not len(df):
                self.progress(f'Expected piecewise routing table for link {pl}, but no rows')
                continue
            self.write_csv('piecewise-routing-%s'%(pl),df)

    def _extract_routing_configuration(self):
        self._extract_models_and_parameters('link.routing','routing_models','fr')
        self._extract_models_and_parameters('link.constituents','transportmodels','cr')

        self._extract_piecewise_routing_tables()
        # link_models = self.v.model.link.routing.model_table()

        # transport_models = self.v.model.link.constituents.model_table()
        # transport_params = self.v.model.link.constituents.tabulate_parameters()
        # self.write_csv('routing_models',link_models)
        # for model_type, table in transport_params.items():
        #     self.write_csv('fr-%s'%model_type,table)

        # # self.write_csv('routing_params',link_params)
        # self.write_csv('transportmodels',transport_models)

        # for model_type, table in transport_params.items():
        #     self.write_csv('cr-%s'%model_type,table)

    def _extract_generation_configuration(self):
        self._extract_models_and_parameters('catchment.generation','cgmodels','cg')
        # generation_models = self.v.model.catchment.generation.model_table()
        # generation_parameters = self.v.model.catchment.generation.tabulate_parameters()

        # for model_type, table in generation_parameters.items():
        #     self.write_csv('cg-%s'%model_type,table)

        # self.write_csv('cgmodels',generation_models)

    def _extract_demand_configuration(self):
        constraint = dict(node_types='ExtractionNodeModel')
        extraction_params = self.v.model.node.tabulate_parameters(**constraint)
        
        if not len(extraction_params):
            self.progress('No extraction points. Skipping water user extraction')
            return

        extraction_params = extraction_params['RiverSystem.Nodes.SupplyPoint.ExtractionNodeModel']
        names = self.v.model.node.names(**constraint)
        is_extractive = self.v.model.node.get_param_values('IsExtractive',**constraint)
        extraction_params['IsExtractive'] = extraction_params.NetworkElement.map(dict(zip(names,is_extractive)))
        # extractions = list(extraction_params['NetworkElement'])
        self.write_csv('extraction_point_params',extraction_params)

        water_users = self.v.model.node.water_users.names()
        if len(water_users):
            self.progress('Extracting information for %d water users'%len(water_users))

        demands={}
        for wu in water_users:
            # d = self.v.model.node.water_users.get_param_values('DemandModel.Name',nodes=wu)[0]
            demand_type = self.v.model.node.water_users.get_param_values('DemandModel',nodes=wu)[0]
        #     assert len(d) == 1
        #     d = d[0]
            if demand_type.endswith('TimeSeriesDemandNodeModel'):
                demands[wu] = self.v.model.node.water_users.get_data_sources('DemandModel.Order',nodes=wu)[0]
            elif demand_type.endswith('MonthlyDemandNodeModel'):
                txt = self.v.model.node.water_users.get_param_values('DemandModel.Quantities',nodes=wu)[0]       
                demands[wu] = pd.DataFrame([{'month':ln[0],'volume':float(ln[1])} for ln in [ln.split(' ') for ln in txt.splitlines()]])
            else:
                raise Exception('Unsupported demand model: %s'%demand_type)

        for node,demand in demands.items():
            if isinstance(demand,pd.DataFrame):
                self.write_csv('monthly-pattern-demand-%s'%node,demand)
                continue

            if demand == '':
                logger.info('No demand time series configured for node: %s'%node)
                continue

            data_source = '/'.join(demand.split('/')[2:-2])
            ds = self.v.data_source(data_source)['Items'][0]['Details']
            ds = ensure_units(ds,'m3/s',lbl=data_source)

            self.write_csv('timeseries-demand-%s'%node,ds)

    def _extract_loss_configuration(self):
        loss_nodes = self.v.model.node.losses.names()

        if len(loss_nodes):
            self.progress('Extracting information for %d loss nodes'%len(loss_nodes))

        params = self.v.model.node.losses.tabulate_parameters()
        params = params.get('RiverSystem.Nodes.Loss.LossNodeModel',[])
        if len(params):
            self.write_csv('loss_params',params)

        for loss in loss_nodes:
            loss_table = self.v.model.node.losses.loss_table(loss)
            self.write_csv('loss-table-%s'%loss,loss_table)

    def _extract_storage_configuration(self):
        params = self.v.model.node.storages.tabulate_parameters()

        if not len(params):
            logger.info('No storages in model')
            return

        params = params['RiverSystem.Nodes.StorageNodeModel']
        self.progress('Extracting information for %d storages'%len(params))

        self.write_csv('storage_params',params)

        for storage in list(params['NetworkElement']):
            self.progress('Extracting information for storage %s'%storage)
            lva = self.v.model.node.storages.lva(storage)
            self.write_csv('storage_lva_%s'%storage,lva)

        outlet_links = {}
        outlets={}
        releases={}
        for ne in list(params['NetworkElement']):
            outlet_links[ne] = self.v.model.node.storages.outlets(ne)
            for link in outlet_links[ne]:
                outlets[link] = self.v.model.node.storages.releases(ne,link)
                for rel in outlets[link]:
                    releases[(ne,rel)] = self.v.model.node.storages.release_table(ne,rel)
        storage_meta = {
            'outlet_links':outlet_links,
            'outlets':outlets
        }
        self.write_json('storage_meta',storage_meta)

        for (storage,release),table in releases.items():
            self.write_csv('storage_release_%s_%s'%(storage,release),table)

        self.progress('Extracting storage water quality configuration')
        self._extract_models_and_parameters('node.constituents','storage-wq','swq',nodes=list(params.NetworkElement),aspect='model')

        self.progress('Extracting storage climate data')
        input_map =  self.v.model.node.storages.tabulate_inputs()
        if len(input_map):
            input_map = input_map['RiverSystem.Nodes.StorageNodeModel']
        storage_climate = self._retrieve_input_timeseries(input_map)
        self.write_csv('storage_climate',storage_climate)

    def _write_data_source_timeseries(self,data_source_map,ref_col,fn_template):
        fn_template = Template(fn_template)
        SEC_TO_DAY=24*60*60
        ML_TO_M3 = 1e3
        ML_PER_DAY_TO_M3_PER_SEC=ML_TO_M3/SEC_TO_DAY
        MG_TO_KG=1e-6
        L_TO_M3=1e-3
        MG_PER_LITER_TO_KG_PER_M3 = MG_TO_KG/L_TO_M3
        for _,row in data_source_map.iterrows():
            data_source_path = row[ref_col]
            if (data_source_path is None) or not data_source_path.startswith('/dataSources/'):
                continue
                
            comp = data_source_path.split('/')
            data_source = comp[2]
            input_set = comp[3]
            column = comp[4]

            df = self.v.data_source_item(data_source,column,input_set)

            # Declared units live on the FRAME's attrs, keyed by column name.
            # df[col].attrs is a COPY of the frame's attrs, so reading a unit
            # per-column yields the whole map and writing one is discarded.
            units_map = df.attrs.setdefault('units',{})
            for col in df.columns:
                units = units_map.get(col)
                if units is None:
                    logger.debug('No units on %s',col)
                    continue
                if units=='ML/d':
                    df[col] *= ML_PER_DAY_TO_M3_PER_SEC
                elif units=='mg/L':
                    df[col] *= MG_PER_LITER_TO_KG_PER_M3
                units_map[col] = units

            self.write_csv(fn_template.substitute(row),df)

    def _extract_external_inflows(self):
        inflow_params = self.v.model.node.tabulate_parameters(node_types='InjectedFlow')

        if not len(inflow_params):
            self.progress('No inflow nodes in model')
            return

        inflow_params = inflow_params['RiverSystem.Nodes.Inflow.InjectedFlow']
        inflow_data_sources = self.v.model.node.tabulate_inputs('InjectedFlow')
        self._write_data_source_timeseries(inflow_data_sources,'Flow','timeseries-inflow-${NetworkElement}')

        played_constituents = self.v.model.node.constituents.tabulate_inputs(node_types='InjectedFlow',aspect='played')
        played_constituents = played_constituents.get('RiverSystem.Constituents.ConstituentPlayedValue',None)

        if played_constituents is not None:
            self._write_data_source_timeseries(played_constituents,
                                            'ConstituentConcentration',
                                            'timeseries-inflow-concentration-${Constituent}-${NetworkElement}')

            self._write_data_source_timeseries(played_constituents,
                                            'ConstituentLoad',
                                            'timeseries-inflow-load-${Constituent}-${NetworkElement}')

    def extract_source_config(self):
        self.current_dest = self.dest
        self._ensure()

        self.progress('Getting data sources')
        self.data_sources = self.v.data_sources()

        self._extract_structure()
        self._extract_storage_configuration()
        self._extract_demand_configuration()
        self._extract_external_inflows()
        self._extract_loss_configuration()

        self._extract_runoff_configuration()
        self._extract_generation_configuration()
        self._extract_routing_configuration()

    def _get_recorder_batches(self):
        recorders = []
        recorders.append([
            {
                'recorder':{
                    'RecordingElement':'Functions'
                },
                'label':'functions'
            }
        ])
        for sse in STANDARD_SOURCE_ELEMENTS:
            recorders.append([{'recorder':{'RecordingElement':sse},'retriever':{'RecordingVariable':sse},'label':sse.replace(' ','_').lower()}])
        for ssv in STANDARD_SOURCE_VARIABLES:
            rec = {'recorder':{'RecordingVariable':ssv},'label':ssv.replace(' ','_')}
            if ssv in FU_FLOW_VARIABLES:
                # The variable matches by substring, so it also records every constituent's series
                # mentioning it (eg Constituents@N_DIN@Quick Flow Mass, ...@Quick Flow Load Out):
                # ~23 for each runoff series wanted. Only the runoff series are retrieved.
                rec['exclude'] = [{'RecordingElement':'Constituents','RecordingVariable':ssv}]
                rec['key'] = rec['label'] + '[no constituents]'
            recorders.append([rec])
        recorders.append([{'recorder':{'RecordingVariable':sv},'label':sv.replace(' ','_').lower()} for sv in SOURCE_STORAGE_VARIABLES])

        constituents = self.v.model.get_constituents()
        for c in constituents:
            recorders.append([{'recorder':{'RecordingVariable':'Constituents@%s@%s'%(c,cv)},'label':'%s%s'%(c,lbl)} for cv,lbl in zip(CONSTITUENT_VARIABLES,CONSTITUENT_VARIABLE_LABELS)])
        # for cv in CONSTITUENT_VARIABLES:
        #     recorders += [{'RecordingVariable':'Constituents@%s@%s'%(c,cv)} for c in constituents]
        return recorders

    def _configure_key_recorders(self):
        recorders = [{'RecordingElement':re} for re in STANDARD_SOURCE_ELEMENTS] + \
            [{'RecordingVariable':rv} for rv in STANDARD_SOURCE_VARIABLES + SOURCE_STORAGE_VARIABLES]

        constituents = self.v.model.get_constituents()
        for cv in CONSTITUENT_VARIABLES:
            recorders += [{'RecordingVariable':'Constituents@%s@%s'%(c,cv)} for c in constituents]

        self.v.configure_recording(enable=recorders)
        self.progress('Configured recorders')

    def check_time_period(self,start=None,end=None):
        '''Log the period covered by the model's input data and warn about any input time
        series that do not cover the requested start..end (dd/mm/yyyy strings or dates).

        Returns the list from period_coverage_issues, or None if the check could not be made.
        Never raises: this is diagnostic only.'''
        self._period_issues = None
        try:
            data_sources = getattr(self,'data_sources',None)
            if data_sources is None:
                data_sources = self.v.data_sources()
                self.data_sources = data_sources
            data_start, data_end = common_data_period(data_sources)
            if data_start is not None:
                self.progress(f'Input data sources together cover {data_start:%Y/%m/%d} to {data_end:%Y/%m/%d}')
            if start is None and end is None:
                self.progress('No time period requested: running with the period configured in the Source project')
                self._period_issues = []
                return self._period_issues
            issues = period_coverage_issues(data_sources,_parse_run_date(start),_parse_run_date(end))
            self._period_issues = issues
            if issues:
                logger.warning('TIME PERIOD: requested %s to %s. %s',start,end,
                               describe_coverage_issues(issues,data_sources))
            else:
                self.progress(f'All input time series cover the requested period {start} to {end}')
            return issues
        except Exception:
            logger.warning('Could not check input data coverage of the requested time period',exc_info=True)
            return None

    def _describe_run_failure(self,exc,start,end,batch_ix,n_batches):
        lines = [f'Simulation failed (batch {batch_ix+1} of {n_batches}) '
                 f'for requested period {start or "<project default>"} to {end or "<project default>"}: '
                 f'{type(exc).__name__}: {exc}']
        if self._period_issues:
            lines.append('Likely cause: the requested time period extends beyond the input data.')
            lines.append(describe_coverage_issues(self._period_issues,getattr(self,'data_sources',None)))
        state = self.veneer_state or {}
        crash = state.get('crash')
        if crash:
            lines.append(f'Veneer reported: {crash["line"]}')
        elif state.get('exited'):
            lines.append('The Veneer process exited during the run.')
        context = (crash or {}).get('context') or state.get('context')
        if context:
            lines.append('Last Veneer output:')
            lines.extend('  | '+ln for ln in context[-15:])
        if state.get('log_path'):
            lines.append(f'Full Veneer output: {state["log_path"]}')
        return '\n'.join(lines)

    def _retrieval_options(self):
        '''How to retrieve results from this Veneer: many series per request, several requests at
        once, from a Veneer known to serve that correctly; otherwise a series at a time.'''
        try:
            version = int(self.v.retrieve_json('/').get('Version') or 0)
        except Exception:
            version = 0
        if version != getattr(self,'_retrieval_version',None):
            self._retrieval_version = version
            if version >= CONCURRENT_RETRIEVAL_PROTOCOL:
                self.progress(f'Veneer protocol {version}: retrieving results in bulk, '
                              f'{self.retrieval_threads} requests at a time')
            else:
                self.progress(f'Veneer protocol {version} (before {CONCURRENT_RETRIEVAL_PROTOCOL}): '
                              'retrieving results a series at a time')
        if version >= CONCURRENT_RETRIEVAL_PROTOCOL:
            return dict(parallel=self.retrieval_threads,bulk=True)
        return dict(parallel=1,bulk=False)

    def _run_days(self,start,end):
        '''Days simulated, for estimating memory. Unknown (the project's own period): 50 years.'''
        try:
            return (_parse_run_date(end) - _parse_run_date(start)).days + 1
        except (TypeError,ValueError):
            return 50*366

    def _veneer_memory(self):
        pid = (self.veneer_state or {}).get('pid')
        return rb.process_memory_bytes(pid) if pid else (None,None)

    def _plan_batches(self,groups,start,end,start_batch):
        '''Batches of recorder groups to run, and the group keys in each.

        With a memory budget (self.memory_budget, bytes) and counts of the series each group
        records (self.recorder_costs_fn), as many groups as fit go in each run. Otherwise, or for
        groups with no count yet, one group per run.

        The plan is saved (RECORDER_BATCHES_FN). Continuing (start_batch > 0), the saved plan's
        batches before start_batch are kept, as progress counts them, and the rest re-planned.
        A run started before plans were saved continues one group per run.'''
        by_key = {rb.group_key(g):g for g in groups}
        plan_fn = os.path.join(self.dest,RECORDER_BATCHES_FN)
        saved = _read_json(plan_fn) if start_batch > 0 else None
        if start_batch > 0 and not saved:
            self.progress('No saved batch plan: continuing with one recorder group per run')
            return groups,[[k] for k in by_key]

        done = [list(keys) for keys in (saved or {}).get('batches',[])[:start_batch]]
        done_keys = {k for keys in done for k in keys}
        remaining = [g for k,g in by_key.items() if k not in done_keys]

        costs = rb.read_costs(self.recorder_costs_fn) if self.recorder_costs_fn else {}
        budget = self.memory_budget
        days = self._run_days(start,end)
        if budget:
            base,_ = self._veneer_memory()
            if base is None:
                base = DEFAULT_MODEL_MEMORY_GB * rb.GB
                self.progress(f'Veneer\'s memory use is unknown: allowing {DEFAULT_MODEL_MEMORY_GB} GB for the model')
            capacity = rb.series_capacity(budget,base,days)
            self.progress(f'Memory budget {budget/rb.GB:.0f} GB per run; the loaded model uses '
                          f'{base/rb.GB:.1f} GB, leaving room to record {capacity:,} series over {days:,} days')
            plan = rb.plan_batches(remaining,costs,capacity)
            for _,keys,series in plan:
                if series is not None and series > capacity:
                    self.progress(f'WARNING: {keys[0]} alone records ~{series:,} series, more than the budget '
                                  f'allows; running it alone, needing ~'
                                  f'{rb.estimated_bytes(series,base,days)/rb.GB:.0f} GB')
        else:
            plan = [(g,[rb.group_key(g)],costs.get(rb.group_key(g))) for g in remaining]

        unknown = [keys[0] for _,keys,series in plan if series is None]
        if budget and unknown:
            self.progress(f'{len(unknown)} recorder group(s) not run on this model before, so run alone: '
                          + ', '.join(unknown))
        batches = [[r for k in keys for r in by_key[k]] for keys in done] + [b for b,_,_ in plan]
        keys = done + [k for _,k,_ in plan]
        estimates = [None]*len(done) + [s for _,_,s in plan]
        for ix in range(len(done),len(batches)):
            est = '' if estimates[ix] is None else \
                f', ~{estimates[ix]:,} series, ~{rb.estimated_bytes(estimates[ix],0,days)/rb.GB:.0f} GB recording'
            self.progress(f'Batch {ix+1} of {len(batches)}: {len(keys[ix])} group(s){est}')
        os.makedirs(self.dest,exist_ok=True)
        with open(plan_fn,'w') as fp:
            json.dump(dict(batches=keys,estimated_series=estimates,days=days,
                           memory_budget_gb=budget and budget/rb.GB),fp,indent=1)
        return batches,keys

    def _record_batch_cost(self,keys,series,days):
        '''Note how many series a run recorded (for planning later runs) and how its memory
        compared with the estimate. Never raises.'''
        try:
            if self.recorder_costs_fn:
                rb.update_costs(self.recorder_costs_fn,keys,series)
            current,peak = self._veneer_memory()
            if peak:
                self.progress(f'Veneer memory: {current/rb.GB:.1f} GB now, {peak/rb.GB:.1f} GB at peak; '
                              f'{series:,} series over {days:,} days is {rb.estimated_bytes(series,0,days)/rb.GB:.1f} GB')
        except Exception:
            logger.warning('Could not record the series this run recorded',exc_info=True)

    def extract_source_results(self,start=None,end=None,batches=False,start_batch=0,before_batch=_BEFORE_BATCH_NOP,**kwargs):
        self.current_dest = self.results
        self._ensure()

        self.check_time_period(start,end)

        recording_batches = self._get_recorder_batches()
        batch_keys = [[rb.group_key(g)] for g in recording_batches]
        if not batches:
            recording_batches = [[item for sublist in recording_batches for item in sublist]]
            batch_keys = [[k for ks in batch_keys for k in ks]]
        else:
            recording_batches,batch_keys = self._plan_batches(recording_batches,start,end,start_batch)
        days = self._run_days(start,end)
        for ix,batch in enumerate(recording_batches):
            if ix<start_batch:
                self.progress(f'Skipping batch {ix} for incremental run')
                continue
            before_batch(self,ix,batch)
            self.v.drop_all_runs()

            self.progress('Running batch %d of %d, with %d recorders'%(ix+1,len(recording_batches),len(batch)))
            self.progress('Running to get:\n* '+('\n* '.join([r['label'] for r in batch])))

            recorders = [r['recorder'] for r in batch]        
            self.v.configure_recording(enable=recorders,disable=[{}])
            exclusions = [x for r in batch for x in r.get('exclude',[])]
            if exclusions:
                # Veneer applies the disables first, so recorders without exclusions get back
                # anything another recorder's exclusions took (eg Constituents@..@Total Flow Mass)
                self.v.configure_recording(enable=[r['recorder'] for r in batch if not r.get('exclude')],
                                           disable=exclusions)

            self.v.model.simulation.configure_assurance_rule(level='Warning',category='Data Sources')

            try:
                self.v.run_model(start=start,end=end,**kwargs)
            except Exception as e:
                msg = self._describe_run_failure(e,start,end,ix,len(recording_batches))
                logger.error(msg)
                raise SimulationFailedError(msg,start=start,end=end,batch=ix,
                                            period_issues=self._period_issues) from e
            self.progress('Simulation done.')

            run_summary = self.v.retrieve_run()
            results_df = run_summary['Results'].as_dataframe()
            self.progress('Got %d results'%len(results_df))
            self._record_batch_cost(batch_keys[ix],len(results_df),days)

            for r in batch:
                retriever = r.get('retriever',r['recorder'])
                name_fn = veneer.name_for_location
                rv = retriever.get('RecordingVariable','')
                if rv.endswith(' Flow') or r['label'].endswith('generation'):
                    name_fn = veneer.name_for_fu_and_sc
                ts_results = self.v.retrieve_multiple_time_series(run_data=run_summary,criteria=retriever,name_fn=name_fn,
                                                                  **self._retrieval_options())
                self.write_csv(r['label'],ts_results)

            # self.write_csv('results',results_df)
        return
        # variables = set(results_df.RecordingVariable)

        # downstream = self.v.retrieve_multiple_time_series(run_data=r,criteria={'RecordingVariable':'Downstream Flow Volume'},name_fn=veneer.name_for_location)
        # self.progress('Got downstream flow')
        # self.write_csv('downstream_vol',downstream)

        # upstream = self.v.retrieve_multiple_time_series(run_data=r,criteria={'RecordingVariable':'Upstream Flow Volume'},name_fn=veneer.name_for_location)
        # self.progress('Got upstream flow')
        # self.write_csv('upstream_vol',upstream)

        # runoff = self.v.retrieve_multiple_time_series(run_data=r,criteria={'RecordingVariable':'Quick Flow'},name_fn=veneer.name_for_fu_and_sc)
        # self.write_csv('runoff',runoff)

        # baseflow = self.v.retrieve_multiple_time_series(run_data=r,criteria={'RecordingVariable':'Slow Flow'},name_fn=veneer.name_for_fu_and_sc)
        # self.write_csv('baseflow',baseflow)

        # totalflow = self.v.retrieve_multiple_time_series(run_data=r,criteria={'RecordingVariable':'Total Flow'},name_fn=veneer.name_for_fu_and_sc)
        # self.write_csv('totalflow',totalflow)

        # def download_constituent_outputs(suffix,fn_suffix,name_fn=veneer.name_for_location):
        #     constituent_variables = [v for v in variables if v.startswith('Constituents@') and v.endswith(suffix)]
        #     self.progress(constituent_variables)
        #     for cv in constituent_variables:
        #         con = cv.split('@')[1].replace(' ','')
        #         self.progress(con)
        #         ts = self.v.retrieve_multiple_time_series(run_data=r,criteria={'RecordingVariable':cv},name_fn=name_fn)
        #         self.write_csv(con+fn_suffix,ts)
        #         self.progress('Downloaded %s %s'%(con,fn_suffix))

        # for cv,lbl in zip(CONSTITUENT_VARIABLES,CONSTITUENT_VARIABLE_LABELS):
        #     download_constituent_outputs(cv,lbl)

        # for sv in SOURCE_STORAGE_VARIABLES:
        #     ts = self.v.retrieve_multiple_time_series(run_data=r,criteria={'RecordingVariable':sv},name_fn=veneer.name_for_location)
        #     self.write_csv(sv.replace(' ','_').lower(),ts)


UNIT_CONVERSIONS={
    'None':DefaultDict(lambda: None),
    'ML':{
        'm3':1e3
    },
    'd':{
        's':86400
    }
}

def conversion_factor(src_units,dest_units,lbl):
    if src_units is None:
        lbl = '' if lbl is None else f' in {lbl}'
        logger.warn(f'Missing source units {lbl}, assuming no conversion factor')
        return 1.0

    dest_units = dest_units.split('/')
    src_units = src_units.split('/')

    conversions = [1.0 if src==dest else UNIT_CONVERSIONS[src][dest] for src,dest in zip(src_units,dest_units)]
    if None in conversions:
        lbl = '' if lbl is None else f' in {lbl}'
        logger.warn(f'Missing source units {lbl}, assuming no conversion factor')
        return 1.0

    if len(conversions)>1:
        return conversions[0]/conversions[1]
    return conversions[0]

def ensure_units(dataframe,dest_units,lbl=None):
    # Declared units live on the FRAME's attrs, keyed by column name — see the
    # note in _write_data_source_timeseries.
    units_map = dataframe.attrs.setdefault('units',{})
    for col in dataframe.columns:
        factor = conversion_factor(units_map.get(col),dest_units,lbl)
        if factor != 1.0:
            logger.info(f'Converting {col} with factor {factor}')
            dataframe[col] *= factor
            units_map[col] = dest_units
    return dataframe

def _base_arg_parser(model=True):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-c','--config',help='JSON configuration file')
    parser.add_argument('-e','--extractedfiles',help='Parent directory for model files extracted from Source',default='.')
    if model:
      parser.add_argument('model',type=str,help='Name of model to be converted (eg the name of the RSPROJ file without the file extension)')

    return parser

def _parse_time_period_arg(txt):
    result = txt.split('-')
    if len(result)!=2:
        raise argparse.ArgumentTypeError(f'{txt} is not a valid time period')
    return result

def _arg_parser():
    parser = _base_arg_parser()
    parser.add_argument('-s','--sourceversion',help='Source version number',default='4.5.0')
    parser.add_argument('--port',help='Port number of running Veneer instance',type=int,default=0)
    parser.add_argument('-p','--plugins',type=str,nargs='*',help='Path to plugin (DLL) file to load',default=[])
    parser.add_argument('-v','--veneerpath',help='Path (directory) containing Veneer command line files. If not provided, or not existing, will attempt to create using sourceversion and build paths')
    parser.add_argument('--remote',help='Start Veneer command line with "allow remote connections"',action='store_true',default=False)
    parser.add_argument('-b','--buildpath',help='Path (directory) containing Veneer builds')
    parser.add_argument('--timeperiod',help='Time period for converted model (format yyyy/mm/dd-yyyy/mm/dd)',type=_parse_time_period_arg,default=None)#'2000/01/01-2000/12/31')
    parser.add_argument('--autotimeperiod',action='store_true',default=False,
                        help='If a run fails while some input time series do not cover the requested '
                             '--timeperiod, narrow the period to what every input series covers and '
                             'run every batch again (once). The period used is recorded in '
                             f'{RUN_PERIOD_FN}. Note every data source counts, used by the model or not.')
    parser.add_argument('--memorybudget',type=float,default=None,metavar='GB',
                        help='Memory (GB) each simulation run may use. With it, as many groups of recorders '
                             'are recorded per run as fit, using counts of the series each records '
                             '(see --recordercosts); without it, one group per run.')
    parser.add_argument('--recordercosts',metavar='DIR',default=None,
                        help='Folder of <model>.json files counting the series each group of recorders '
                             'records, kept up to date by each run (default: recorder_costs beside the '
                             'model\'s extraction folder)')
    parser.add_argument('--retrievalthreads',type=int,default=DEFAULT_RETRIEVAL_THREADS,metavar='N',
                        help=f'Requests to make of Veneer at once when retrieving results, with Veneer protocol '
                             f'{CONCURRENT_RETRIEVAL_PROTOCOL} or later (default {DEFAULT_RETRIEVAL_THREADS})')
    parser.add_argument('--continue',help='Continue from previos terminated run',action='store_true',default=False)
    parser.add_argument('--startuptimeout',type=float,default=DEFAULT_STARTUP_TIMEOUT,
                        help='Seconds to wait for Veneer to load the project and become ready '
                             f'(default {DEFAULT_STARTUP_TIMEOUT:g}; 0 waits indefinitely). Large models on '
                             'older Source versions can take well over the default.')
    return parser

def _parsed_args(parser):
    args = vars(parser.parse_args())
    config_path = args['config'] or ''
    if config_path:
        print(f'Reading from {config_path}')
        with open(config_path,'r') as fp:
            config_vals = json.load(fp)
            for k,v in args.items():
                if (k not in config_vals) or (v != parser.get_default(k)):
                    config_vals[k]=v
            # config_vals.update(args)
            args = config_vals
    else:
        print('No config file')
    return args

# def _get_veneer_command_line(veneer=None,sourceversion=None,buildpath=None,**kwargs):
#     pass

def _get_veneer(model_fn,port,veneerpath,sourceversion,buildpath,plugins,log_dir=None,**kwargs):
    '''Returns (start, stop, state).

    start() launches Veneer (unless connecting to an existing instance on `port`) and returns a
    client. stop() kills it, and is safe to call when nothing is running. state is a dict,
    updated in place, holding the current instance's captured output path ('log_path') and
    anything the crash watch has found ('crash', 'exited', 'context').

    With log_dir, each start() tees Veneer's output to a new file under log_dir, so output from
    earlier instances (eg before a restart between batches) is kept.'''
    state = {}
    if port:
        client = veneer.Veneer(port)
        def _nop():pass
        def _get():
            return client
        return _get, _nop, state

    if not veneerpath:
        veneerpath = tempfile.mkdtemp('-veneer-extract-config')

    exe_path = os.path.join(veneerpath,VENEER_EXE_FN)
    if not os.path.exists(exe_path):
        cmd = create_command_line(buildpath,source_version=sourceversion,dest=veneerpath)
        assert str(cmd)==exe_path
    
    process_details = {}
    def start():
        # Validate the project file up-front. Otherwise Veneer would start, fail to load the
        # project, and the manage.start() failure message — though now more detailed — would
        # be a less direct way to surface what is really a simple "file not found" condition.
        if model_fn and not os.path.exists(model_fn):
            raise FileNotFoundError(
                'Source project file not found: %r. '
                'Pass the full path to an existing .rsproj as the first positional argument.'
                % model_fn
            )
        for k in ('crash','exited','context','log_path'):
            state.pop(k,None)
        capture_dir = None
        if log_dir:
            process_details['starts'] = process_details.get('starts',0) + 1
            capture_dir = os.path.join(log_dir,'start_%02d'%process_details['starts'])
        startup_timeout = kwargs.get('startuptimeout',DEFAULT_STARTUP_TIMEOUT)
        startup_timeout = float(startup_timeout) if startup_timeout else None  # 0/None: wait indefinitely
        proc,port,log_paths = manage.start(model_fn,1,debug=True,remote=kwargs.get('remote',True),
                                           veneer_exe=exe_path,additional_plugins=plugins,
                                           capture_output_dir=capture_dir,return_log_paths=True,
                                           startup_timeout=startup_timeout)
        process = proc[0]
        process_details['process'] = process
        state['pid'] = process.pid
        log_path = log_paths[0]
        if log_path:
            state['log_path'] = log_path
            watch = _VeneerCrashWatch(log_path,process.pid,state,kill=lambda: kill_all_now([process]))
            watch.start()
            process_details['watch'] = watch
            logger.info('Veneer (PID %d, port %d) output captured to %s',process.pid,port[0],log_path)
        client = veneer.Veneer(port[0])
        return client

    def stop():
        watch = process_details.pop('watch',None)
        if watch is not None:
            watch.stop()
        process = process_details.pop('process',None)
        if process is None:
            return
        logger.info('Stopping veneer process with PID:%d',process.pid)
        try:
            kill_all_now([process])
        except Exception:
            logger.warning('Could not stop Veneer process %d',process.pid,exc_info=True)

    return start,stop,state

def extract(converter_constructor,model,extractedfiles,run_args=None,**kwargs): # port,buildpath,veneerpath,sourceversion,plugins
    print(f'Extracting {model}...')
    # BUT... how to also use
    for k,v in kwargs.items():
        print(k,v)

    model_fn = model
    model = model.split('/')[-1].split('\\')[-1].split('.')[0]
    dest_dir = os.path.join(extractedfiles,model)
    start_veneer, stop_veneer, veneer_state = _get_veneer(model_fn,log_dir=os.path.join(dest_dir,'veneer_logs'),**kwargs)

    # Whatever happens, don't leave Veneer running: a crashed legacy VeneerCmd otherwise sits
    # waiting for Enter, holding memory, after this process has reported the failure.
    try:
        _extract(converter_constructor,model,model_fn,dest_dir,run_args,start_veneer,stop_veneer,veneer_state,**kwargs)
    except BaseException as e:
        logger.error('Extraction of %s failed: %s: %s',model,type(e).__name__,e)
        raise
    finally:
        stop_veneer()
    print(f'Extraction of {model} complete')

def _extract(converter_constructor,model,model_fn,dest_dir,run_args,start_veneer,stop_veneer,veneer_state,**kwargs):
    veneer_client = start_veneer()

    scenario_info = veneer_client.scenario_info()
    print(scenario_info)
    progress_fn = os.path.join(dest_dir,'progress.txt')
    def write_progress(stage:int):
        os.makedirs(dest_dir,exist_ok=True)
        with open(progress_fn,'w') as fp:
            fp.write(f'{stage}\n')

    def get_progress()->int:
        if not os.path.exists(progress_fn):
            return -1
        with open(progress_fn,'r') as fp:
            ln = fp.readline()
            return int(ln.strip())

    converter = converter_constructor(veneer_client,
                                    dest_dir,
                                    progress=logging.info)
    converter.veneer_state = veneer_state
    budget = kwargs.get('memorybudget')
    converter.memory_budget = float(budget)*rb.GB if budget else None
    costs_dir = kwargs.get('recordercosts') or os.path.join(os.path.dirname(os.path.abspath(dest_dir)),'recorder_costs')
    converter.recorder_costs_fn = os.path.join(costs_dir,model+'.json')
    converter.retrieval_threads = int(kwargs.get('retrievalthreads') or DEFAULT_RETRIEVAL_THREADS)

    start_stage = get_progress() if kwargs.get('continue',False) else -1
    if start_stage < 0:
        # Forget any earlier run's progress, so a --continue after this attempt fails part way
        # through the configuration doesn't skip to where that earlier run got to
        write_progress(-1)
        converter.extract_source_config()
        write_progress(0)
    else:
        print('Skipping main extraction in incremental run')

    def between_batches(extractor,ix,batch):
        print('Running batch %d for %s'%(ix,model))
        write_progress(ix)
        if ix > 0:
            stop_veneer()
            v = start_veneer()
            v.drop_all_runs()
            converter.v = v

    run_args = dict(run_args or {})
    time_period = kwargs.get('timeperiod',None)
    if time_period:
        run_args['start'],run_args['end'] = [_run_date(_parse_run_date(d)) for d in time_period]
    requested = (run_args.get('start'),run_args.get('end'))
    auto = bool(kwargs.get('autotimeperiod',False))
    period_fn = os.path.join(dest_dir,RUN_PERIOD_FN)

    narrowed_by = None
    if start_stage >= 0:
        # Continuing: keep to a period an earlier attempt narrowed to, so every batch matches
        earlier = _read_json(period_fn)
        if earlier and earlier.get('narrowed') and \
           tuple(earlier.get('requested') or (None,None)) == _iso_period(requested):
            run_args['start'],run_args['end'] = [_run_date(_parse_run_date(d)) for d in earlier['used']]
            narrowed_by = earlier.get('reason')
            logging.info('Continuing with the period %s to %s that an earlier attempt narrowed to',
                         run_args['start'],run_args['end'])

    while True:
        _write_run_period(period_fn,requested,(run_args.get('start'),run_args.get('end')),narrowed_by)
        print('Running with arguments',run_args)
        try:
            converter.extract_source_results(batches=True,start_batch=start_stage,before_batch=between_batches,**run_args)
            return
        except SimulationFailedError as e:
            if not auto or narrowed_by is not None or not e.period_issues:
                raise
            narrowed = narrowed_time_period(getattr(converter,'data_sources',None),
                                            _parse_run_date(e.start),_parse_run_date(e.end))
            if narrowed is None:
                raise
            new_start,new_end = [_run_date(d) for d in narrowed]
            narrowed_by = (f'the run for {e.start} to {e.end} failed (batch {e.batch+1}) and '
                           f'{len(e.period_issues)} input time series do not cover that period')
            logger.warning('TIME PERIOD AUTO: %s. Narrowing to %s to %s, the period every input '
                           'time series covers, and running every batch again.',
                           narrowed_by,new_start,new_end)
            run_args['start'],run_args['end'] = new_start,new_end
            # Every batch again, so all results are for the one period
            start_stage = 0
            stop_veneer()
            converter.v = start_veneer()

def _run_date(d):
    '''A date as run_model takes it (dd/mm/yyyy).'''
    return f'{d:%d/%m/%Y}'

def _iso_period(period):
    return tuple(None if d is None else f'{_parse_run_date(d):%Y-%m-%d}' for d in period)

def _read_json(fn):
    try:
        with open(fn,'r') as fp:
            return json.load(fp)
    except (OSError,ValueError):
        return None

def _write_run_period(fn,requested,used,narrowed_by):
    '''Record the period results are being run for (None: the period set in the project).'''
    os.makedirs(os.path.dirname(fn),exist_ok=True)
    with open(fn,'w') as fp:
        json.dump(dict(requested=_iso_period(requested),used=_iso_period(used),
                       narrowed=narrowed_by is not None,reason=narrowed_by),fp,indent=2)

    # TODO: Delete veneer command line

if __name__=='__main__':
    args = _parsed_args(_arg_parser())
    extract(SourceExtractor,**args)
