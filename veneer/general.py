try:
    from urllib import quote
except:
    from urllib.parse import quote

import requests
import threading

import json
import logging
import re
from pathlib import PureWindowsPath
from datetime import datetime, timedelta
from .server_side import VeneerIronPython
from .utils import SearchableList, _stringToList, read_veneer_csv, objdict, \
    restricted_data_source_name, DATA_SOURCE_CONTRACT #, deprecate_async
import pandas as pd
import numpy as np
# Source
from . import extensions
from .extensions import _extend_network
from .ts_naming_functions import *

PRINT_URLS = False
PRINT_ALL = False
PRINT_SCRIPTS = False

MODEL_TABLES = ['fus']

def log(text):
    import sys
    print('\n'.join(_stringToList(text)))
    sys.stdout.flush()


MAX_ERROR_LOG_LINES = 50
MAX_ERROR_BODY_CHARS = 4000

class VeneerHTTPError(requests.HTTPError):
    '''
    An HTTP error response from Veneer, carrying the details from the response body.

    Veneer reports failures (eg a failed run) with a JSON fault body containing a message,
    the server-side stack trace and, for runs, the Source log captured during the run.
    These details are included in the exception text and are also available as attributes:

    status_code: HTTP status code
    url: URL requested
    message: Message from the fault, if any
    stack_trace: Server-side stack trace, if any
    log: List of Source log messages captured during a failed run, if any
    fault: The parsed JSON fault (dict), or None if the body wasn't JSON
    body: The raw response body text

    Subclasses requests.HTTPError, so existing `except requests.HTTPError` handlers still apply.
    '''
    def __init__(self, status_code, url, body, reason=None, method=None, response=None):
        self.status_code = status_code
        self.url = url
        self.body = body or ''
        self.reason = reason
        self.method = method
        self.fault = None
        try:
            parsed = json.loads(self.body) if self.body.strip() else None
            if isinstance(parsed, dict):
                self.fault = parsed
        except ValueError:
            pass
        fault = self.fault or {}
        self.message = fault.get('Message')
        self.stack_trace = fault.get('StackTrace')
        self.log = fault.get('Log') or []
        super(VeneerHTTPError, self).__init__(self._describe(), response=response)

    def _describe(self):
        kind = 'Client' if 400 <= self.status_code < 500 else 'Server'
        headline = '%d %s Error' % (self.status_code, kind)
        if self.reason:
            headline += ': %s' % self.reason
        if self.url:
            headline += ' for %s%s' % ((self.method + ' ') if self.method else '', self.url)
        lines = [headline]

        if self.fault is None:
            if self.body.strip():
                body = self.body
                if len(body) > MAX_ERROR_BODY_CHARS:
                    body = body[:MAX_ERROR_BODY_CHARS] + '... [truncated]'
                lines += ['Response body:', body]
            return '\n'.join(lines)

        lines += _describe_fault(self.fault)
        if self.log:
            log = self.log
            lines.append('Run log:')
            if len(log) > MAX_ERROR_LOG_LINES:
                lines.append('  ... [%d earlier lines omitted; see .log]' % (len(log) - MAX_ERROR_LOG_LINES))
                log = log[-MAX_ERROR_LOG_LINES:]
            lines += ['  %s' % l for l in log]
        return '\n'.join(lines)

def _describe_fault(fault, inner=False):
    lines = []
    exc_type = fault.get('ExceptionType')
    message = fault.get('Message')
    if exc_type or message:
        prefix = 'Caused by: ' if inner else ''
        lines.append(prefix + ': '.join([s for s in [exc_type, message] if s]))
    if fault.get('PythonStackTrace'):
        lines += ['Python stack trace:', fault['PythonStackTrace']]
    if fault.get('StackTrace'):
        lines += ['Server stack trace:', fault['StackTrace']]
    if isinstance(fault.get('InnerException'), dict):
        lines += _describe_fault(fault['InnerException'], inner=True)
    if not lines and not inner:
        lines = ['Response body:', json.dumps(fault)]
    return lines

logger = logging.getLogger(__name__)

def _raise_for_status(resp):
    '''
    Like requests' Response.raise_for_status, but raises VeneerHTTPError with the response body details.
    '''
    if resp.status_code < 400:
        return
    request = getattr(resp, 'request', None)
    raise VeneerHTTPError(resp.status_code, resp.url, resp.text, reason=resp.reason,
                          method=getattr(request, 'method', None), response=resp)

def _file_stem(filename):
    """A filename without its folder or extension, whichever separators it uses:
    Source runs on Windows, but veneer-py may not."""
    stem = PureWindowsPath(filename).stem
    return stem or filename

def _keepable_data_source_name(name):
    """`name` as Source keeps it for a data source, with a warning if that differs."""
    kept = restricted_data_source_name(name)
    if kept != name:
        logger.warning('Data source %r is named %r, as Source would rename it.', name, kept)
    return kept

def _scripts_disabled(exc):
    """Whether exc is Veneer refusing a server side script ("Allow Scripts" is off)."""
    if isinstance(exc, VeneerHTTPError):
        return exc.status_code == 403
    return 'Script disabled' in str(exc)

def _veneer_url_safe_id_string(s):
    return s.replace('#', '').replace('/', '%2F').replace(':', '')

def from_url(url,live=None):
  protocol,path = url.split('://')
  if protocol=='file':
    return Veneer(protocol=protocol,prefix=path,port=None,host=None,live=False)

  if live is None:
    live = True # assume live for http url

  path = path.split('/')
  host = path[0]
  path = '/'.join(path[1:])
  host = host.split(':')
  if len(host)>1:
    port = int(host[1])
  host = host[0] or 'localhost'
  return Veneer(port=port,host=host,prefix=path,live=live)

#@deprecate_async
class Veneer(object):
    '''
    Acts as a high level client to the Veneer web service within eWater Source.

    Property Options
    ----------------
    double_escape_slashes: boolean (default: True)
      True: Replace forward slash in identifer with %252F (eg for data sources in folders)
      False: Replace forward slash in identifer with %2F
    '''

    def __init__(self, port=9876, host='localhost', protocol='http', prefix='', live=True,
                 trust_env=None, proxies=None):
        '''
        Instantiate a new Veneer client.

        Parameters:

        port, host, protocol: Connection information for running Veneer service (default 9876, localhost, http)

        prefix: path prefix for all queries. Useful if Veneer is running behind some kind of proxy

        live: Connecting to a live Veneer service or a statically served copy of the results? Default: True

        trust_env: Whether the underlying requests Session should consult environment variables
        (HTTP_PROXY, HTTPS_PROXY, NO_PROXY, REQUESTS_CA_BUNDLE, .netrc, etc). Default: None, which
        means True for non-loopback hosts and False for loopback hosts (localhost/127.0.0.1/::1).
        This avoids the common case where a corporate HTTP_PROXY causes requests to a local Veneer
        instance to be tunnelled through (and timed out by) the proxy.

        proxies: Optional dict of proxy URLs to use, e.g. {'http': 'http://proxy:8080'}. Pass an
        empty dict ({}) or {'http': None, 'https': None} to force-disable proxies. If provided,
        this takes precedence over the trust_env default.
        '''
        self.port = port
        self.host = host
        self.protocol = protocol
        self.prefix = prefix
        self.live_source = live
        self.last_script = None
        if protocol and protocol.startswith('file'):
          self.base_url = '%s://%s'%(protocol,prefix)
        else:
          self.base_url = "%s://%s:%d%s" % (protocol, host, port, prefix)

        if self.live_source:
            self.data_ext = ''
            self.img_ext = ''
        else:
            self.data_ext='.json'
            self.img_ext='.png'

        self.model = VeneerIronPython(self)
        self.double_escape_slashes = True
        self._session = self._build_session(trust_env, proxies)

    def _build_session(self, trust_env, proxies):
        session = requests.Session()
        is_loopback = self.host in ('localhost', '127.0.0.1', '::1')
        loopback_default = trust_env is None and proxies is None and is_loopback
        if trust_env is None:
            trust_env = not is_loopback
        session.trust_env = trust_env
        if proxies is not None:
            session.proxies = dict(proxies)
        elif loopback_default:
            session.proxies = {'http': None, 'https': None}
        return session

    def make_connection(self):
        '''
        Create a new HTTP connection to the Veneer service.
        '''
        import http.client as hc
        return hc.HTTPConnection(self.host, port=self.port)

    def dispose(self):
        '''
        Dispose of the connection object for the current Veneer service.
        '''
        self._session.close()

    def shutdown(self):
        '''
        Stop the Veneer server (and shutdown the command line if applicable)
        '''
        try:
            self.post_json('/shutdown')
        except ConnectionResetError:
            return
        raise Exception(
            "Connection didn't reset. Shutdown may not have worked")

    def _replace_inf(self, text):
        return re.sub('":(-?)INF', '":\\1Infinity', text)

    def url(self,url):
        if self.protocol=='file':
            return self.prefix + url
        if url.startswith('/'):
            url = url[1:]
        return '%s://%s:%d%s/%s'%(self.protocol,self.host,self.port,self.prefix,url)

    def _thread_session(self):
        '''An HTTP session for the calling thread, configured as this client's own (a
        requests.Session isn't safe to share between threads).'''
        local = self.__dict__.setdefault('_thread_local', threading.local())
        session = getattr(local, 'session', None)
        if session is None:
            session = requests.Session()
            session.trust_env = self._session.trust_env
            session.proxies = dict(self._session.proxies)
            local.session = session
        return session

    def retrieve_json(self, url, allow_status=None, session=None):
        '''
        Retrieve data from the Veneer service at the given url path.

        url: Path to required resource, relative to the root of the Veneer service.
        allow_status: Optional list of HTTP status codes that should return None instead of raising an exception.
        session: requests session to use (default: this client's own)
        '''
        # self.url() already applies self.prefix once; don't pre-apply it here too. Harmless
        # with the common prefix='' (''+anything==anything), but doubled the prefix for any
        # caller using a non-empty one (e.g. a per-instance proxy prefix), producing a path
        # like /sessions/X/instances/Y/sessions/X/instances/Y/ready.
        query_url = url + self.data_ext
        if PRINT_URLS:
            print("*** %s - %s ***" % (url, query_url))
        if self.protocol == 'file':
            text = open(self.prefix + query_url).read()
        else:
            resp = (session or self._session).get(self.url(query_url))
            if allow_status and resp.status_code in allow_status:
                return None
            _raise_for_status(resp)
            text = resp.text

        text = self._replace_inf(text)
        if PRINT_ALL:
            print(json.loads(text))
            print("")
        try:
            return json.loads(text)
        except Exception as e:
            raise Exception(
                'Error parsing response as JSON. Retrieving %s and received:\n%s' % (url, text[:100]))

    def retrieve_csv(self, url,**kwargs):
        '''
        Retrieve data from the Veneer service, at the given url path, in CSV format.

        url: Path to required resource, relative to the root of the Veneer service.

        NOTE: CSV responses are currently only available for time series results
        '''
        query_url = self.prefix + url
        if PRINT_URLS:
            print("*** %s - %s ***" % (url, query_url))

        if self.protocol == 'file':
            query_url += '.csv'
            print(query_url)
            with open(query_url) as fp:
                text = fp.read()
        else:
            url = url + self.data_ext
            url = quote(url)
            if len(kwargs):
                url += '?' + '&'.join([f'{key}={val}' for key,val in kwargs.items()])

            resp = self._session.get(self.url(url),headers={"Accept": "text/csv"})
            _raise_for_status(resp)
            text = resp.text

        result = read_veneer_csv(text)
        if PRINT_ALL:
            print(result)
            print("")
        return result

    def retrieve_image(self,resource):
        from PIL import Image
        import io
        url = self.url(resource+self.img_ext)
        if url.startswith('http://') or url.startswith('https://'):
            response = self._session.get(url)
            _raise_for_status(response)
            image = Image.open(io.BytesIO(response.content))
            return image
        return Image.open(url)

#    @deprecate_async
    def update_json(self, url, data, run_async=False):
        '''
        Issue a PUT request to the Veneer service to update the data held at url

        url: Path to required resource, relative to the root of the Veneer service.

        data: Data to update.

        NOTE: This method will typically be used internally, by other Veneer methods.
        Usually, you will want to call one of these other methods to update something specific.
        For example, configure_recording to enable and disable time series recorders in the model.
        '''
        return self.send_json(url, data, 'PUT', run_async)

#    @deprecate_async
    def send_json(self, url, data, method, run_async=False):
        payload = json.dumps(data)
        headers = {'Content-type': 'application/json',
                   'Accept': 'application/json'}
        return self.send(url, method, payload, headers, run_async)

#    @deprecate_async
    def post_json(self, url, data=None, run_async=False):
        return self.send_json(url, data, 'POST', run_async)

#    @deprecate_async
    def send(self, url, method, payload=None, headers={}, run_async=False):
        if run_async:
            conn = self.make_connection()
            conn.request(method, url, payload, headers=headers)
            return conn

        resp = self._session.request(method, self.url(url), data=payload, headers=headers)
        _raise_for_status(resp)
        code = resp.status_code
        content = resp.text
        if code == 302:
            return code, resp.headers.get('Location')
        elif code == 200:
            resp_body = content
            return code, (json.loads(resp_body) if len(resp_body) else None)

        return code, content

    def status(self):
        return self.retrieve_json('/')

#    @deprecate_async
    def run_server_side_script(self, script, run_async=False):
        '''
        Run an IronPython script within Source.

        Requires Veneer to be running with 'Allow Scripts' option.

        script: the full text of an IronPython script to execute from within Source.

        NOTE: In many cases, it is possible (and desirable) to call helper methods within Veneer.model,
        rather than write your own IronPython script.
        '''
        if PRINT_SCRIPTS:
            print(script)
        self.last_script = script
        result = self.post_json('/ironpython', {'Script': script},
                                run_async=run_async)
        if run_async:
            return result
        code, data = result
        if code == 403:
            raise Exception('Script disabled. Enable scripting in Veneer')
        return data

    def source_version(self):
        '''
        Returns the version of Source we are connected to, if available.

        Returns list of four integers [major,minor,build,revision] or
        Returns [0,0,0,0] if unknown.
        '''
        info = self.retrieve_json('/')
        if hasattr(info,'keys'):
            return [int(i) for i in info['SourceVersion'].split('.')]
        return [0,0,0,0]

    def scenario_info(self):
        return self.retrieve_json('/')

    def select_scenario(self, scenario):
        '''
        Select a scenario to make activate.

        scenario: Name, or 0 based index, of the scenario to select. This should be one of the scenarios available in the Source model.
        '''
        return self.post_json(f'/scenario/{scenario}')

    def configure_recording(self, enable=[], disable=[],run_async=False):
        '''
        Enabled and disable time series recording in the Source model.

        enable: List of time series selectors to enable,

        disable: List of time series selectors to disable

        Note: Each time series selector is a python dictionary object with up to four keys:
          * NetworkElement
          * RecordingElement
          * RecordingVariable
          * FunctionalUnit

        These are used to match time series available from the Source model. A given selector may match
        multiple time series. For example, a selector of {'RecordingVariable':'Downstream Flow Volume'}
        will match Downstream Flow Volume from all nodes and links.

        Any empty dictionary {} will match ALL time series in the model.

        So, for example, you could disable ALL recording in the model with

        v = Veneer()
        v.configure_recording(disable=[{}])

        Note, the time series selectors in enable and disable may both match the same time series in some cases.
        In this case, the 'enable' will take effect.
        '''
        def get_many(src, keys, default):
            return [src.get(k, default) for k in keys]

        def translate(rule):
            keys = ['NetworkElement', 'RecordingElement', 'RecordingVariable']
            vals = get_many(rule, keys, '')
            if vals[2] == '':
                vals[2] = vals[1]
            if 'FunctionalUnit' in rule:
                vals[0] += '@@' + rule['FunctionalUnit']

            all_known_keys = set(['FunctionalUnit'] + keys)
            invalid_keys = set(rule.keys()) - (all_known_keys)
            if len(invalid_keys):
                raise Exception("Unknown recording keys: %s" %
                                (str(invalid_keys)))
            return 'location/%s/element/%s/variable/%s' % tuple(vals)

        modifier = {'RecordNone': [translate(r) for r in disable],
                    'RecordAll': [translate(r) for r in enable]}
        return self.update_json('/recorders', modifier,run_async=run_async)

    #@deprecate_async
    def run_model(self, params=None, start=None, end=None, run_async=False, name=None, **kwargs):
        '''
        Trigger a run of the Source model

        params: Python dictionary of parameters to pass to Source. Should match the parameters expected
                of the running configuration. (If you just want to set the start and end date of the simulation,
                use the start and end parameters

        start, end: The start and end date of the simulation. Should be provided as Date objects or as text in the dd/mm/yyyy format

        run_async: (default False). If True, the method will return immediately rather than waiting for the simulation to finish.
               Useful for triggering parallel runs. Method will return a connection object that can then be queried to know
               when the run has finished.

        name: Name to assign to run in Source results (default None: let Source name using default strategy)

        kwargs: optional named parameters to be used to update the params dictionary

        Note on run parameters and Veneer protocol version:
            Any run parameters supplied here (including start/end and anything in params/kwargs)
            are applied to the scenario's running configuration. The behaviour of that change
            depends on the Veneer plugin version, which you can check via v.status()['Version']:

            - Protocol version 20260716 and later: run parameters apply to this run ONLY. The
              running configuration is restored to its previous values once the run finishes
              (on success, failure or cancellation), so a subsequent run_model() call that omits
              a parameter uses the scenario's own configured value rather than the value from a
              previous call.
            - Earlier protocol versions: run parameters are applied PERMANENTLY to the running
              configuration. A value supplied on one call persists to later runs and, if the
              project is saved, into the saved project. To reproduce this durable behaviour
              against a newer Veneer, change the configuration in the Source GUI (or via the API)
              rather than relying on run_model().

        In the default behaviour (run_async=False), this method will return once the Source simulation has finished, and will return
        the URL of the results set in the Veneer service
        '''

        if params is None:
            params = {}

        params.update(kwargs)

        if not start is None:
            params['StartDate'] = to_source_date(start)
        if not end is None:
            params['EndDate'] = to_source_date(end)

        if not name is None:
            params['_RunName'] = name

    #   conn.request('POST','/runs',json.dumps({'parameters':params}),headers={'Content-type':'application/json','Accept':'application/json'})
        if run_async:
            conn = self.make_connection()
            conn.request('POST', '/runs', json.dumps(params),
                        headers={'Content-type': 'application/json', 'Accept': 'application/json'})
            return conn

        resp = self._session.post(
            self.url('/runs'),
            json=params,
            headers={'Content-type': 'application/json', 'Accept': 'application/json'},
            allow_redirects=False)
        _raise_for_status(resp)
        code = resp.status_code
        content = resp.text

        return self.process_run_response(code, content,resp.headers)

    def _wait_for_run(self,conn):
        resp = conn.getresponse()
        code = resp.getcode()
        content = resp.read().decode('utf-8')
        return self.process_run_response(code, content, resp.headers)

    def run_status(self):
        '''
        Return the status of the currently running run (eg a run started with run_async=True, or started from another session)
        '''
        return self.retrieve_json('/runs/status')

    def cancel_run(self):
        '''
        Cancel the currently running run (eg a run started with run_async=True, or started from another session)
        '''
        return self.post_json('/runs/cancel')

    def process_run_response(self,code, content,headers=None):
        if code == 302:
            return code, (headers or {}).get('Location')
        elif code == 200:
            return code, None
        elif code >= 400:
            raise VeneerHTTPError(code, self.url('/runs'), content, method='POST')
        else:
            return code, content

    def drop_run(self, run='latest'):
        '''
        Tell Source to drop/delete a specific set of results from memory.

        run: Run number to delete. Default ='latest'. Valid values are 'latest' and integers from 1
        '''
        assert self.live_source
        resp = self._session.delete(self.url('/runs/%s' % str(run)))
        _raise_for_status(resp)
        code = resp.status_code
        content = resp.text
        return code

    def drop_all_runs(self):
        '''
        Tell Source to drop/delete ALL current run results from memory
        '''
        runs = self.retrieve_runs()
        while len(runs) > 0:
            self.drop_run(int(runs[-1]['RunUrl'].split('/')[-1]))
            runs = self.retrieve_runs()

    def retrieve_runs(self):
        '''
        Retrieve the list of available runs.

        Individual runs can be used with retrieve_run to retrieve a summary of results
        '''
        return self.retrieve_json('/runs')

    def retrieve_run(self, run='latest'):
        '''
        Retrieve a results summary for a particular run.

        This will include references to all of the time series results available for the run.

        run: Run to retrieve. Either 'latest' (default) or an integer run number from 1
        '''
        run = run.split('/')[-1]
        if run == 'latest' and not self.live_source:
            all_runs = self.retrieve_json('/runs')
            result = self.retrieve_json(all_runs[-1]['RunUrl'])
        else:
            result = self.retrieve_json('/runs/%s' % str(run), allow_status=[404])
        if result is None:
            return None
        result['Results'] = SearchableList(result['Results'])
        return result

    def network(self):
        '''
        Retrieve the network from Veneer.

        The result will be a Python dictionary in GeoJSON conventions.

        The 'features' key of the returned dictionary will be a SearchableList, suitable for querying for
        different properties - eg to filter out just nodes, or links, or catchments.

        Example: Find all the node names in the current Source model

        v = Veneer()
        network = v.network()
        nodes = network['features'].find_by_feature_type('node')
        node_names = nodes._unique_values('name')
        '''
        res = self.retrieve_json('/network')
        res['_v']=self
        return _extend_network(res)

    def model_table(self,table='fus'):
        from io import StringIO
        txt = self.retrieve_csv('/tables/%s'%table)
        sio = StringIO(txt)
        df = pd.read_csv(sio)
        df = df.set_index('Catchment')
        return df

    def functions(self):
        '''
        Return a SearchableList of the functions in the Source model.
        '''
        return SearchableList(self.retrieve_json('/functions'))

    def update_function(self, fn, value):
        '''
        Update a function within Source

        fn: str, name of function to update.
        '''
        fn = fn.split('/')[-1]
        url = '/functions/' + fn.replace('$', '')
        payload = {
            'Name': fn,
            'Expression': str(value)
        }
        return self.update_json(url, payload)

    def function(self,name):
        '''
        Return expression of a particular function
        '''
        if not name.startswith('$'):
            name = '$' + name
        all_functions = self.functions()
        try:
            return all_functions.find_one_by_Name(name)['Expression']
        except IndexError:
            return all_functions.find_one_by_FullName(name)['Expression']

    def variables(self):
        '''
        Return a SearchableList of the function variables in the Source model
        '''
        result = self.retrieve_json('/variables')
        for v in result:
            if v.get('TimeSeriesDataSources',None) is None:
                continue
            v['TimeSeriesDataSources'] = {e['Key']:e['Value'] for e in v['TimeSeriesDataSources']}
        return SearchableList(result)

    def variable(self, name):
        '''
        Returns details of a particular variable
        '''
        name = name.replace('$', '')
        return self.retrieve_json('/variables/%s' % name)

    def variable_time_series(self, name):
        '''
        Returns time series for a particular variable
        '''
        name = name.replace('$', '')
        url = '/variables/%s/TimeSeries' % name
        result = self.retrieve_json(url)
        df = pd.DataFrame(self.convert_dates(result['Events'])).set_index(
            'Date').rename(columns={'Value': result['Name']})
        extensions._apply_time_series_helpers(df)
        return df

    def update_variable_time_series(self, name, timeseries):
        name = name.replace('$', '')
        url = '/variables/%s/TimeSeries' % name

        if hasattr(timeseries, 'columns'):
            date_format = '%m/%d/%Y'
            payload = {}
            events = zip(timeseries.index, timeseries[timeseries.columns[0]])
            payload['Events'] = [
                {'Date': d.strftime(date_format), 'Value': v} for d, v in events]
            payload['StartDate'] = timeseries.index[0].strftime(date_format)
            payload['EndDate'] = timeseries.index[-1].strftime(date_format)
            timeseries = payload

        return self.update_json(url, timeseries)

    def variable_piecewise(self, name):
        '''
        Returns piecewise linear function for a particular variable
        '''
        name = name.replace('$', '')
        url = '/variables/%s/Piecewise' % name
        result = self.retrieve_json(url)
        return pd.DataFrame(result['Entries'], columns=[result[c] for c in ['XName', 'YName']])

    def update_variable_piecewise(self, name, values):
        '''
        Update piecewise linear function for a given variable.

        name: str, variable name to update.
        '''
        name = name.replace('$', '')
        url = '/variables/%s/Piecewise' % name
        if hasattr(values, 'columns'):
            payload = {}
            entries = list(
                zip(values[values.columns[0]], values[values.columns[1]]))
            payload['Entries'] = [[float(x), float(y)] for (x, y) in entries]
            payload['XName'] = values.columns[0]
            payload['YName'] = values.columns[1]
            values = payload

        print(values)
        return self.update_json(url, values)

    def data_sources(self):
        '''
        Return a SearchableList of the data sources in the Source model

        Note: Returns a summary (min,max,mean,etc) of individual time series - NOT the full record.

        You can get the time series by retrieving individual data sources (`data_source` method)
        '''
        return SearchableList(self.retrieve_json('/dataSources'))

    def data_source(self, name):
        '''
        Return an individual data source, by name.

        Note: Will include the each time series associated with the data source IN FULL
        '''
        prefix = '/dataSources/'

        if name.startswith(prefix):
            name = name.replace(prefix,'')

        if name.startswith('/'):
            name = name[1:]

        name = name.replace('/','%2F')
        if self.double_escape_slashes:
            name = name.replace('%2F','%252F')

        name = prefix + name

        result = self.retrieve_json(name)

        def _transform_details(details):
            if 'Events' in details[0]['TimeSeries']:
                data_dict = {d['Name']: d['TimeSeries']['Events']
                             for d in details}
                df = self._create_timeseries_dataframe(data_dict, common_index=False)
                # Units go on the FRAME's attrs, keyed by column name. Assigning
                # to df[col].attrs writes to a temporary Series (which holds a
                # COPY of the frame's attrs), so the units are silently lost.
                df.attrs['units'] = {d['Name']: d['TimeSeries']['Units']
                                     for d in details}
                return df

            # Slim Time Series...
            ts = details[0]['TimeSeries']

            start_t = parse_veneer_date(ts['StartDate'])
            end_t = parse_veneer_date(ts['EndDate'])
            freq = ts['TimeStep'][0]
            index = pd.date_range(start_t, end_t, freq=freq)
            data_dict = {d['Name']: d['TimeSeries']['Values'] for d in details}
            df = pd.DataFrame(data_dict, index=index)
            # Frame-level attrs — see note above: per-column assignment is lost.
            df.attrs['units'] = {d['Name']: d['TimeSeries']['Units']
                                 for d in details}

            extensions._apply_time_series_helpers(df)
            return df

        def _transform_data_source_item(item):
            item['Details'] = _transform_details(item['Details'])
            return item

        result['Items'] = SearchableList(
            [_transform_data_source_item(i) for i in result['Items']])
        return result

    def create_data_source(self, name, data=None, units=None, precision=3, reload_on_run=False,
                           data_source_name=None):
        '''
        Create a new data source (name) using a Pandas dataframe (data)

        If no dataframe is provided, name is interpreted as a filename, which Source
        will load directly (and reload before each run if reload_on_run=True).

        Returns the name of the new data source - the one to assign from.

        data_source_name: name to give the new data source. Defaults to `name` for a
            dataframe, and to the file's stem (its name without folder or extension:
            'C:\\inputs\\flow.csv' -> 'flow') for a file.

            The name is put through Source's naming rule first (see
            veneer.utils.restricted_data_source_name): '.', '@', '>', ',' and backslash
            become '_', with a warning. Source's interface would otherwise rename the
            data source that way when it showed it, so its name would depend on whether
            Source has its interface open.

            A Veneer with protocol version DATA_SOURCE_CONTRACT (20261027, see
            v.status()['Version']) or later names the data source as it creates it,
            applies Source's rule itself, and reports the name it kept, which is the
            one returned. No server side script is needed.

            An older Veneer loads a file from the data source's name, so a file-based
            data source is created under its filename and then named by a server side
            script, which requires the "Allow Scripts" option in Veneer. Without it,
            the data source keeps the name Source gives it - the filename, or with its
            interface open the filename put through the rule above - and a warning says
            so. With Source's interface open, such a Veneer cannot create a data source
            at all on Source 6.10 (HTTP 400); veneer-py then creates it with a server
            side script on Source's UI thread instead.

            Any other data source already of that name is replaced, as Veneer replaces
            one created under an existing name: assignments from its columns move to the
            columns of the same name in the new data source, and it is removed. Where
            veneer-py does the replacing (an older Veneer), a warning names any columns
            whose assignments had nowhere to go; a newer Veneer logs them itself.

            NOTE: Up to veneer-py 0.2.1, a file-based data source was named after the
            filename as given (eg 'C:\\inputs\\flow.csv'), names were not put through
            Source's rule, and this returned the HTTP response rather than the name.

        units: units to apply to the columns of the new data source.

            Units must be identifiers recognised by Source: the short or alternate names
            of the units built in to Source (eg 'ML/d', 'mm/d', 'm3/s') or compound
            expressions of recognised components (eg 'ML/day'). Unrecognised units cause
            an error ("Unrecognised units: ..."). Use v.model.predefined_units() to see
            the full list of recognised units.

            Provide a single unit (applied to every column) or a comma separated string
            of units (applied to columns in order, cycling if there are more columns
            than units).

            When a dataframe is provided, units defaults to 'mm/day' (for backwards
            compatibility) and is applied by the Veneer service when it creates the
            time series.

            When loading from a file, the Veneer service (at least up to Source 6.1)
            ignores units at creation time. Instead, Source infers units from the file,
            including any units embedded in CSV column headers - a column named
            "Flow (ML/d)" loads as "Flow" with units of ML/d. If units are specified
            here, veneer-py applies them after creation with a server side script,
            which requires the "Allow Scripts" option in Veneer.

            NOTE: With reload_on_run=True, Source re-reads the file before each run and
            re-derives units from the CSV column headers, so header-embedded units take
            effect on every load and override units applied via this parameter. When the
            file's headers carry no units, units applied via this parameter persist
            across reloads (verified on Source 5.30, 5.60 and 6.10) - unless a
            column's bare header parses as a Source unit (eg 'A', amperes). That
            column reloads with the header's units, which clash with the applied ones:
            the reload fails ("Loaded units are not commensurate with the previously
            defined units") and the run does not complete. Embedding units in the
            column headers (eg "Flow (ML/d)") works whatever the columns are called,
            so it is the robust choice for reloaded file-based data sources, and the
            file remains self-describing.
        '''
        from_file = data is None
        if data_source_name is None:
            data_source_name = _file_stem(name) if from_file else name
        version = self._protocol_version()
        contract = version >= DATA_SOURCE_CONTRACT
        if contract or not from_file:
            data_source_name = _keepable_data_source_name(data_source_name)
        # An older Veneer loads a file from the data source's name, so a file data
        # source is created under its filename there, and renamed afterwards.
        group_name = name if (from_file and not contract) else data_source_name

        dummy_data_group = {}
        dummy_data_group['Name'] = group_name
        dummy_item = {}
        dummy_item['Name'] = 'Item for %s' % group_name
        dummy_item['InputSets'] = ['Default Input Set']

        dummy_detail = {}
        dummy_detail['Name'] = 'Details for %s' % group_name
        dummy_detail['TimeSeries'] = {}

        #dummy_item['Details'] = [dummy_detail]
        if data is not None:
            dummy_item['DetailsAsCSV'] = data.to_csv(
                float_format='%%.%df' % precision)
        dummy_item['ReloadOnRun'] = reload_on_run

        if units is None:
            # File-based sources: don't force units the user didn't ask for.
            dummy_item['UnitsForNewTS'] = 'mm/day' if data is not None else ''
        else:
            dummy_item['UnitsForNewTS'] = units
        if from_file and contract:
            dummy_item['Filename'] = name
            # Veneer ignores units for a file: they are applied below instead.
            dummy_item['UnitsForNewTS'] = ''
        dummy_data_group['Items'] = [dummy_item]

        response = None
        try:
            _, response = self.post_json('/dataSources', data=dummy_data_group)
        except VeneerHTTPError as e:
            if contract or not self._create_data_source_on_ui_thread(
                    dummy_data_group, e, version):
                raise

        if contract:
            # The server applies Source's naming rule itself, and its name is the one kept.
            given = (response or {}).get('Name') or data_source_name
            if given != data_source_name:
                logger.warning('Data source %r is named %r, as Source would rename it.',
                               data_source_name, given)
            if from_file and units is not None:
                self.model.set_data_source_units(given, units)
            return given

        if not from_file:
            return data_source_name

        try:
            given, dropped = self.model._name_file_data_source(name, data_source_name)
        except Exception as e:
            if not _scripts_disabled(e):
                raise
            given = self._name_given_to_file_data_source(name)
            logger.warning(
                'Could not name the data source loaded from %r %r: naming it needs '
                'Veneer\'s "Allow Scripts" option. It keeps the name Source gave it: %r',
                name, data_source_name, given)
        else:
            if given != data_source_name:
                logger.warning('Data source %r is named %r, as Source would rename it.',
                               data_source_name, given)
            if dropped:
                logger.warning(
                    'Replaced data source %r. Assignments from its columns %s were dropped: '
                    'the new data source has no columns of those names.',
                    given, ', '.join(repr(c) for c in dropped))

        if units is not None:
            self.model.set_data_source_units(given, units)

        return given

    def _protocol_version(self):
        '''This Veneer's protocol version (v.status()['Version']): 0 for one too old to
        report it.'''
        return int(self.status().get('Version') or 0)

    def _create_data_source_on_ui_thread(self, data_group, error, version):
        '''
        Create a data source whose POST failed, if Source's interface is why.

        Veneer older than DATA_SOURCE_CONTRACT adds the data group on a worker thread.
        With Source's interface open, Source builds a tree node for it there, which
        (on Source 6.10 at least) fails: "The calling thread must be STA". The POST
        returns 400 and leaves an empty data group behind. Veneer ships with Source,
        so a fixed Veneer reaches those users slowly; until then, this does the same
        work in a server side script on Source's UI thread.

        Only for a 400, from a Veneer older than DATA_SOURCE_CONTRACT (`version` is
        its protocol version), with "Allow Scripts" on and Source's interface open.
        Anything else is left to raise.

        Returns True if the data source was created.
        '''
        if error.status_code != 400 or version >= DATA_SOURCE_CONTRACT:
            return False
        try:
            created = self.model._create_data_source_on_ui_thread(data_group)
        except Exception as e:
            if _scripts_disabled(e):
                return False
            raise
        if created:
            logger.info('Created data source %r on Source\'s UI thread: this Veneer could '
                        'not, with Source\'s interface open.', data_group['Name'])
        return created

    def _name_given_to_file_data_source(self, filename):
        '''The name of the most recent data source Veneer created from `filename`, as
        Source left it - found without a server side script.'''
        candidates = (filename, restricted_data_source_name(filename))
        names = [g['Name'] for g in self.retrieve_json('/dataSources')
                 if g['Name'] in candidates]
        return names[-1] if names else filename

    def delete_data_source(self, group):
        '''
        Remove a data source from the Source model

        group: Data group to delete
        '''
        assert self.live_source
        resp = self._session.delete(self.url('/dataSources/%s' % str(quote(group))))
        _raise_for_status(resp)
        code = resp.status_code
        content = resp.text
        return code

    def data_source_item(self, source, name=None, input_set='__all__'):
        if name:
            source = '/'.join([source, input_set,
                               _veneer_url_safe_id_string(name)])
        else:
            name = source

        prefix = '/dataSources/'
        if not source.startswith(prefix):
            source = prefix + source
        result = self.retrieve_json(source)

        def _transform(res):
            if 'TimeSeries' in res:
                df = self._create_timeseries_dataframe({name: res['TimeSeries']['Events']}, common_index=False)
                # Frame-level attrs: df[col].attrs writes to a temporary Series.
                df.attrs['units'] = {df.columns[0]: res['TimeSeries']['Units']}
                return df
            elif 'Items' in res:
                data_dict = {}
                suffix = ''
                units = {}
                for item in res['Items']:
                    if len(res['Items']) > 1:
                        suffix = " (%s)" % item['Name']

                    if 'Details' in item:
                        keys = ["%s%s" % (d['Name'], suffix) for d in item['Details']]
                        update = {
                            (key): d['TimeSeries']['Events'] for key,d in zip(keys,item['Details'])}
                        for k,d in zip(keys,item['Details']):
                            units[k] = d['TimeSeries']['Units']
                        data_dict.update(update)

                df = self._create_timeseries_dataframe(data_dict, common_index=False)
                # Frame-level attrs: df[col].attrs writes to a temporary Series.
                df.attrs['units'] = dict(units)
                return df
            return res

        if isinstance(result, list):
            if len(result) == 1:
                result = result[0]
            else:
                return [_transform(r) for r in result]
        return _transform(result)

    def result_matches_criteria(self, result, criteria,use_regexp=True):
        import re
#        MATCH_ALL='__all__'
        for key, pattern in criteria.items():
            if not key in result:
                return False
            tag = result[key]
            if pattern == tag:
                continue
            #            if pattern==MATCH_ALL: continue
            if use_regexp:
                #            if pattern==MATCH_ALL: continue
                if not re.match(pattern, result[key]):
                    return False
            else:
                if result[key] != pattern:
                    return False
        return True

    def input_sets(self):
        '''
        Return a SearchableList of the input sets in the Source model

        Each input set will be a Python dictionary representing the different information in the input set
        '''
        return SearchableList(self.retrieve_json('/inputSets'))

    def update_input_set(self, name, input_set,run_async=False):
        '''
        Modify the input set and send to Source.

        name: str, name of input set
        input_set: A Python dictionary representing the updated input set. Should contain the same fields as the input set
                   returned from the input_sets method.
        '''
        return self.send_json('/inputSets/%s' % (name.replace(' ', '%20')), method='PUT', data=input_set,run_async=run_async)

    def create_input_set(self, input_set):
        '''
        Create a new input set in Source model.

        input_set: A Python dictionary representing the updated input set. Should contain the same fields as the input set
                   returned from the input_sets method. (eg Configuration,Filename,Name,ReloadOnRun)
        '''
        return self.post_json('/inputSets', data=input_set)

    def apply_input_set(self, name, run_async=False):
        '''
        Have Source apply a given input set
        '''
        return self.send('/inputSets/%s/run' % (name.replace('%', '%25').replace(' ', '%20')), 'POST',run_async=run_async)

    def timeseries_suffix(self,timestep='daily'):
        if timestep == "daily":
            return ''
        if not isinstance(timestep,str):
            return ''
        return "/aggregated/%s" % timestep

    def retrieve_time_series_url(self,url,name_fn=name_element_variable):
        """
        Retrieve one or more time series from a given URL.
        Return the time series in a Pandas DataFrame with date time index.
        """
        data = self.retrieve_json(url)
        series, units, dates = _normalise_time_series_response(data,name_fn,None)
        return self._create_timeseries_dataframe(series, dates)

    def retrieve_multiple_time_series(self, run='latest', run_data=None, criteria={}, timestep='daily', name_fn=name_element_variable,use_regexp=True, precision=None, parallel=1, bulk=False, **query_options):
        """
        Retrieve multiple time series from a run according to some criteria.

        Return all time series in a single Pandas DataFrame with date time index.

        you can an index of run results via run_data. If you don't the method will first retrieve an
        index based on the value of the run parameter (default='latest')

        criteria should be regexps for the fields in a Veneer time series record:
          * NetworkElement
          * RecordingElement
          * RecordingVariable
          * TimeSeriesName
          * TimeSeriesUrl
          * FunctionalUnit

        These criteria are used to identify which time series to retrieve.

        timestep should be one of 'daily' (default), 'monthly', 'annual', or a custom aggregation function.
        *WARNING*: The monthly and annual option uses the corresponding option in the Veneer plugin, which ALWAYS SUMS values,
        regardless of units. So, if you retrieve a rate variable (eg m^3/s) those values will be summed and you will need to
        correct this manually in the returned DataFrame.

        All retrieved time series are returned in a single Data Frame.

        You can specify a function for naming the columns of the Data Frame using name_fn. This function should take
        the results summary (from the index) and return a string. Example functions include:
          * veneer.name_time_series (uses the full name of the time series, as provided by Source)
          * veneer.name_element_variable (DEFAULT: users the name of the network element and the name of the variable)
          * veneer.name_for_location (just use the name of the network element)
          * veneer.name_for_variable (just use the name of the variable)

        precision: Optional integer specifying the number of decimal places returned by the server.

        parallel: number of requests to make at once (default 1). Needs a Veneer that serves
        requests concurrently and correctly (protocol 20261104 or later; older builds can return the
        wrong series under concurrent requests). The result is the same either way.

        bulk: fetch daily series many at a time, with wildcard requests for every location of an
        element and variable, split into date windows (default False; needs protocol 20261104 or
        later). Much faster than a request per series; the result is the same.

        Additional keyword arguments are appended to the time series URL as query string parameters,
        allowing forward-compatibility with new server-side options. Values of None are skipped.
        """
        suffix = self.timeseries_suffix(timestep)
        if precision is not None:
            query_options['precision'] = precision
        query_string = '&'.join('%s=%s' % (k, quote(str(v))) for k, v in query_options.items() if v is not None)
        if query_string:
            suffix = suffix + '?' + query_string

        if run_data is None:
            run_data = self.retrieve_run(run)

        retrieved = {}

        def name_column(result):
            col_name = name_fn(result)
            if col_name in retrieved:
                i = 1
                alt_col_name = '%s %d' % (col_name, i)
                while alt_col_name in retrieved:
                    i += 1
                    alt_col_name = '%s %d' % (col_name, i)
                col_name = alt_col_name
            return col_name

        units_store = {}
        dates = None
        matching = [result for result in run_data['Results']
                    if self.result_matches_criteria(result, criteria, use_regexp)]

        bulk_values, bulk_dates = {}, None
        if bulk and suffix == '' and len(matching) > 1:
            bulk_values, bulk_dates = self._retrieve_bulk(matching, parallel)
        if bulk_values:
            dates = bulk_dates
        pending = [r for r in matching if r['TimeSeriesUrl'] not in bulk_values]

        def fetch(result):
            return self.retrieve_json(result['TimeSeriesUrl'] + suffix,
                                      session=self._thread_session() if parallel > 1 else None)

        if parallel > 1 and len(pending) > 1:
            from concurrent.futures import ThreadPoolExecutor
            executor = ThreadPoolExecutor(max_workers=parallel)
            responses = executor.map(fetch, pending)  # In order, as they arrive
        else:
            executor = None
            responses = map(fetch, pending)
        try:
            for result in matching:
                res = result.copy()
                if result['TimeSeriesUrl'] in bulk_values:
                    # As a request for this series alone gives it, without building its events
                    name, units, values = bulk_values[result['TimeSeriesUrl']]
                    res['Name'] = name
                    res['Units'] = units
                    col_name = name_column(res)
                    retrieved[col_name] = values
                    units_store[col_name] = units
                    continue
                d = next(responses)
                res.update(d)
                data, units, dates = _normalise_time_series_response(res, name_column, dates)
                retrieved.update(data)
                units_store.update(units)
        finally:
            bulk_values.clear()
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

        result = self._create_timeseries_dataframe(retrieved,dates)
        # Frame-level attrs: result[col].attrs writes to a temporary Series.
        result.attrs['units'] = dict(units_store)

        if hasattr(timestep,'__call__'):
            return timestep(result)

        return result

    # Values per wildcard request in _retrieve_bulk (~20 bytes of JSON each)
    BULK_VALUES_PER_REQUEST = 4_000_000

    def _retrieve_bulk(self, matching, parallel=1):
        '''({TimeSeriesUrl: (name, units, values)}, dates) for the run results in matching,
        fetched with wildcard requests: one per element and variable, for all locations, in date
        windows. Results that can't be fetched this way are left out, for the caller to fetch one
        at a time.'''
        from collections import OrderedDict
        from concurrent.futures import ThreadPoolExecutor
        groups = OrderedDict()
        for result in matching:
            url = result['TimeSeriesUrl']
            m = re.match(r'^(/runs/[^/]+/location/)[^/]+(/element/[^/]+/variable/[^/]+)$', url)
            if m:
                groups.setdefault(m.group(1) + '__all__' + m.group(2), set()).add(url)
        if not groups:
            return {}, None
        # The run's period, from one series' header
        head = self.retrieve_json(matching[0]['TimeSeriesUrl'] + '?content=headers')
        head = head['TimeSeries'][0]
        start, end = parse_veneer_date(head['StartDate']), parse_veneer_date(head['EndDate'])
        if head.get('TimeStep') != 'Daily':
            return {}, None
        days = (end - start).days + 1

        requests_ = []
        for group_url, urls in groups.items():
            window = min(max(self.BULK_VALUES_PER_REQUEST // len(urls), 31), days)
            ws = start
            while ws <= end:
                we = min(ws + timedelta(days=window - 1), end)
                requests_.append((group_url, ws, we))
                ws = we + timedelta(days=1)

        def fetch(req):
            group_url, ws, we = req
            resp = self.retrieve_json(f'{group_url}?from={ws:%Y-%m-%d}&to={we:%Y-%m-%d}&content=full',
                                      session=self._thread_session() if parallel > 1 else None)
            wanted = groups[group_url]
            return ws, {ts['SingleURL']: ts for ts in resp.get('TimeSeries', []) if ts.get('SingleURL') in wanted}

        pieces = {}  # url -> [(window start, ts)]
        if parallel > 1 and len(requests_) > 1:
            with ThreadPoolExecutor(max_workers=parallel) as executor:
                fetched = list(executor.map(fetch, requests_))
        else:
            fetched = [fetch(r) for r in requests_]
        for ws, found in fetched:
            for url, ts in found.items():
                pieces.setdefault(url, []).append((ws, ts))

        del fetched
        dates = list(pd.date_range(start, end, freq='D').to_pydatetime())
        result = {}
        for url in list(pieces):
            parts = sorted(pieces.pop(url), key=lambda p: p[0])
            values = [v for _, ts in parts for v in ts['Values']]
            if len(values) != days:
                continue  # Not as expected: fetch it alone
            first = parts[0][1]
            result[url] = (first.get('Name'), first.get('Units'), values)
        return result, dates

    def summarise_timeseries(self,
                             column_attr,
                             run=None,
                             run_data=None,
                             criteria={},
                             timestep='daily',
                             time_shift=0,
                             index_attr=None,
                             scale=1.0,
                             expected_units=None,
                             renames={},
                             report_interval=5000,
                             reporting_window=(None,None),
                             constraint={}):
        '''
        column_attr: meta attribute (derived from criteria) used to name the columns of dataframes
        run,
        run_results
        criteria: dict-like object with keys matching retrieval (eg NetworkElement, etc),
                but where the values of these search criteria can be regular expressions with named groups.
                These named groups are used in summarising the data and attributing the resulting tables
        timestep: daily, monthly, annual, mean-monthly, mean-annual, a grouping function, or None
        index_attr: if timestep is None, index_attr should...
        scale: A scaling factor for the data (eg to change units)
        renames: A nested dictionary of tags and tag values to rename
        report_interval
        '''
        reporting_window = slice(*reporting_window)
        def rename_tags(tags,renames):
            result = {}
            for k,v in tags.items():
                result[k] = v
                if not k in renames:
                    continue

                lookup = renames[k]
                if not v in lookup:
                    continue
                result[k] = lookup[v]
            return result

        units_seen = []
        suffix = self.timeseries_suffix(timestep or 'annual')
        count = 0
        if run_data is None:
            run_data = self.retrieve_run(run)

        criteria = [(k,re.compile(v, re.IGNORECASE)) for k,v in criteria.items()]
        tag_order = None
        summaries = {}

        for ix,result in enumerate(run_data['Results']):
            matching = True
            tags = {}
            for criteria_key, criteria_pattern in criteria:
                match = criteria_pattern.match(result[criteria_key])
                if match is None:
                    matching = False
                    break
                tags.update(rename_tags(match.groupdict(),renames))

            if not matching:
                continue

            filter_out = False
            for k,v in constraint.items():
                if k not in tags:
                    continue # Keep timeseries if the timeseries doesn't have the tag in the constraint
                if tags[k] not in v:
                    filter_out = True
                    break

            if filter_out: continue

            column = tags.pop(column_attr)
            if tag_order is None:
                tag_order = list(tags.keys())

            tag_values = tuple([tags[k] for k in tag_order])

            if not tag_values in summaries:
                summaries[tag_values] = {}
            table = summaries[tag_values]

            data = self.retrieve_json(result['TimeSeriesUrl'] + suffix)
            assert 'Events' in data

            units = data['Units']
            if not units in units_seen:
                print('Units from %s = %s'%(result['TimeSeriesUrl'],units))
                units_seen.append(units)

            table[column] = data['Events']

            count += 1
            if count and (count % report_interval)==0:
                print('Match %d, (row %d/%d)'%(count,ix,len(run_data['Results'])),result['TimeSeriesUrl'],'matches',column, tags)
        print('Units seen: %s'%(','.join(units_seen),))
        if expected_units is not None:
            if len(units_seen) != 1:
                raise Exception(f'Expected units to be {expected_units} but got multiple: {units_seen}')
            units_seen = units_seen[0]
            units_seen = units_seen.replace('Â³','^3')
            if units_seen != expected_units:
                raise Exception(f'Expected units to be {expected_units} but got {units_seen}')

        result = [(dict(zip(tag_order,tags)),self._create_timeseries_dataframe(table,time_shift_hours=time_shift)[reporting_window]*scale) for tags,table in summaries.items()]
        if hasattr(timestep,'__call__'):
            return [(key_tuple,timestep(df)) for (key_tuple,df) in result]
        return result

    def convert_dates(self, events):
        return [{'Date': parse_veneer_date(e['Date']), 'Value':e['Value']} for e in events]

    def _create_timeseries_dataframe(self, data_dict, common_index=True,time_shift_hours=0):
        common_index_simple = common_index if (np.shape(common_index)==tuple()) else None
        if len(data_dict) == 0:
            df = pd.DataFrame()
        elif common_index_simple == True:
            index = [parse_veneer_date(event['Date'])
                     for event in list(data_dict.values())[0]]
            data = {k: [event['Value'] for event in result]
                    for k, result in data_dict.items()}
            df = pd.DataFrame(data=data, index=index)
        elif (common_index_simple == False) or (common_index is None):
            from functools import reduce
            dataFrames = [pd.DataFrame(self.convert_dates(ts)).set_index(
                'Date').rename(columns={'Value': k}) for k, ts in data_dict.items()]
            df = reduce(lambda l, r: l.join(r, how='outer'), dataFrames)
        else:
          index = [parse_veneer_date(d) for d in common_index]
          df = pd.DataFrame(data=data_dict,index=index)

        extensions._apply_time_series_helpers(df)
        if time_shift_hours:
            df.index += timedelta(hours=time_shift_hours)
        return df

def read_sdt(fn):
    ts = pd.read_table(fn, delim_whitespace=True, engine='python',
                       names=['Year', 'Month', 'Day', 'Val'])
    ts['Date'] = ts.apply(lambda row: datetime(
        int(row.Year), int(row.Month), int(row.Day)), axis=1)
    ts = ts.set_index(ts.Date)
    return ts.Val


def to_source_date(the_date):
    if hasattr(the_date, 'strftime'):
        return the_date.strftime('%d/%m/%Y')
    return the_date


def read_rescsv(fn,header_attributes=['WaterFeatureType','Site','Structure']):
    '''
    Read a .res.csv file saved from Source

    Returns
      * attributes - Pandas Dataframe of the various metadata attributes in the file
      * data - Pandas dataframe of the time series
    '''
    import pandas as pd
    import re
    import io
    text = open(fn, 'r').read()

    r = re.compile('\nEOH,*\n')
    header, body = r.split(text)

    r = re.compile('\nEOC,*\n')
    config, headers = r.split(header)

    attribute_names = config.splitlines()[-1].split(',')
    attributes = pd.DataFrame(
        [dict(zip(attribute_names, line.split(','))) for line in headers.splitlines()[1:-1]])

    columns = attributes[header_attributes[0]].copy()
    for ha in header_attributes[1:]:
        columns += ': ' + attributes[ha]

    columns = ['Date'] + list(columns)
    data = pd.read_csv(io.StringIO(body), header=None, index_col=0,
                       parse_dates=True, dayfirst=True, names=columns)

    return attributes, data

def expand_run_results_metadata(run,network):
    '''
    Use to add additional metadata to a run results set. Useful for making more specific queries to
    v.retrieve_multiple_time_series

    Currently:
    * Expands NetworkElement column to add 'feature_type' and 'node_type'

    '''
    features = network['features'].as_dataframe()
    features['node_type'] = features['icon'].str.split('/',expand=True)[2]
    features = features[['name','feature_type','node_type']]
    results = run['Results'].as_dataframe()
    merged = pd.merge(results,features,how='left',left_on='NetworkElement',right_on='name')
    run = run.copy()
    run['Results'] = merged.to_dict(orient='records')
    return run

def load_network(fn:str):
    '''
    Load a Source/Veneer network from a file

    fn: str, path to network file

    Example:

    v = Veneer()
    network = load_network('/path/to/network.json')
    '''
    with open(fn) as f:
        network = json.load(f)
    return _extend_network(network)

def parse_veneer_date(txt):
    if hasattr(txt, 'strftime'):
        return txt
    return datetime.strptime(txt, '%m/%d/%Y %H:%M:%S')

def _normalise_time_series_response(res, name_fn,dates):
    if 'Events' in res:
        col_name = name_fn(res)
        if dates is None:
            dates = [parse_veneer_date(ev['Date']) for ev in res['Events']]
        return {col_name: [ev['Value'] for ev in res['Events']]}, \
               {col_name: res['Units']}, \
               dates

    all_ts = res['TimeSeries']
    start_date = end_date = timestep = None
    units_store = {}
    retrieved = {}
    for ts in all_ts:
        col_name = name_fn(ts)
        units_store[col_name] = ts['Units']

        vals = ts['Values']
        if ts['StartDate'] != start_date or ts['EndDate'] != end_date or ts['TimeStep'] != timestep:
            start_date = ts['StartDate']
            end_date = ts['EndDate']
            timestep = ts['TimeStep']
            s = parse_veneer_date(start_date)
            e = parse_veneer_date(end_date)
            if timestep == 'Daily':
                f = 'D'
            elif timestep == 'Monthly':
                f = 'M'
            elif timestep == 'Annual':
                f = 'A'
            dates = pd.date_range(s, e, freq=f)
        # retrieved[col_name] = [
        #     {'Date': d, 'Value': v} for d, v in zip(dates, vals)]
        retrieved[col_name] = vals
        # Multi Time Series!
    return retrieved, units_store, dates

if __name__ == '__main__':
    # Output
    from .bulk import VeneerRetriever
    destination = sys.argv[1] if len(
        sys.argv) > 1 else "C:\\temp\\veneer_download\\"
    print("Downloading all Veneer data to %s" % destination)
    retriever = VeneerRetriever(destination)
    retriever.retrieve_all(destination)

