'''Diagnostics added to veneer.extract_config so that failed conversions say why.

No Veneer is needed: these exercise the pure helpers (time-period coverage checks and
crash detection in captured Veneer output) and the failure path of extract_source_results
against a stub client.
'''
import os
import tempfile
import threading
import time
from datetime import datetime

import pytest

import veneer.extract_config as ec


def _ds(name, *series):
    '''A /dataSources summary entry, shaped as Veneer returns it.'''
    return {
        'Name': name,
        'Items': [{
            'Name': 'Default Input Set',
            'Details': [
                {'Name': n, 'TimeSeries': {'StartDate': s, 'EndDate': e}}
                for n, s, e in series
            ],
        }],
    }


FULL = _ds('Climate Data',
           ('Rain_SC1', '01/01/1970 00:00:00', '12/31/2023 00:00:00'),
           ('PET_SC1', '01/01/1970 00:00:00', '12/31/2023 00:00:00'))
SHORT = _ds('Cropping Data',
            ('Crop_SC1', '07/01/1993 00:00:00', '06/30/2023 00:00:00'))


def test_parse_run_date_accepts_source_and_iso_formats():
    assert ec._parse_run_date('01/07/1986') == datetime(1986, 7, 1)
    assert ec._parse_run_date('1986/07/01') == datetime(1986, 7, 1)
    assert ec._parse_run_date(None) is None


def test_no_issues_when_every_series_covers_period():
    issues = ec.period_coverage_issues([FULL], datetime(1986, 7, 1), datetime(2023, 6, 30))
    assert issues == []


def test_series_starting_late_is_reported():
    issues = ec.period_coverage_issues([FULL, SHORT], datetime(1986, 7, 1), datetime(2023, 6, 30))
    assert [(i['data_source'], i['series']) for i in issues] == [('Cropping Data', 'Crop_SC1')]
    assert issues[0]['start'] == datetime(1993, 7, 1)


def test_series_ending_early_is_reported():
    issues = ec.period_coverage_issues([SHORT], datetime(1994, 1, 1), datetime(2024, 6, 30))
    assert len(issues) == 1


def test_unparseable_or_missing_dates_are_ignored():
    odd = _ds('Odd', ('x', None, None), ('y', 'not a date', '12/31/2023 00:00:00'))
    assert ec.period_coverage_issues([odd], datetime(1986, 7, 1), datetime(2023, 6, 30)) == []


def test_common_data_period_is_intersection():
    start, end = ec.common_data_period([FULL, SHORT])
    assert start == datetime(1993, 7, 1)
    assert end == datetime(2023, 6, 30)


def test_common_data_period_empty():
    assert ec.common_data_period([]) == (None, None)


def test_describe_coverage_suggests_timeperiod():
    issues = ec.period_coverage_issues([FULL, SHORT], datetime(1986, 7, 1), datetime(2023, 6, 30))
    text = ec.describe_coverage_issues(issues, [FULL, SHORT])
    assert 'Cropping Data' in text
    assert '--timeperiod 1993/07/01-2023/06/30' in text


def test_find_crash_marker():
    assert ec.find_crash_marker('Failure on Port 9879') is not None
    # Legacy VeneerCmd writes UTF-16, so the teed log has NULs between characters
    assert ec.find_crash_marker('F\x00a\x00i\x00l\x00u\x00r\x00e\x00 \x00o\x00n\x00 \x00P\x00o\x00r\x00t\x00') is not None
    assert ec.find_crash_marker('[0] Server started. Ctrl-C to exit') is None


def test_crash_watch_detects_marker_and_kills():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, 'veneer.log')
        open(log, 'w').close()
        killed = threading.Event()
        state = {}
        watch = ec._VeneerCrashWatch(log, pid=None, state=state, poll=0.05,
                                     kill=lambda: killed.set(), is_alive=lambda: True)
        watch.start()
        with open(log, 'a') as fp:
            fp.write('[0] Running\n')
            fp.flush()
            time.sleep(0.15)
            fp.write('Failure on Port 9879\nPress Enter to continue...\n')
        assert killed.wait(2.0)
        watch.join(2.0)
        assert 'Failure on Port 9879' in state['crash']['line']
        assert any('Running' in ln for ln in state['crash']['context'])


def test_crash_watch_reports_unexpected_exit():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, 'veneer.log')
        open(log, 'w').close()
        state = {}
        watch = ec._VeneerCrashWatch(log, pid=None, state=state, poll=0.05,
                                     kill=lambda: None, is_alive=lambda: False)
        watch.start()
        watch.join(2.0)
        assert state.get('exited')


def test_crash_watch_stop_is_quiet():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, 'veneer.log')
        open(log, 'w').close()
        state = {}
        watch = ec._VeneerCrashWatch(log, pid=None, state=state, poll=0.05,
                                     kill=lambda: None, is_alive=lambda: True)
        watch.start()
        watch.stop()
        watch.join(2.0)
        assert not watch.is_alive()
        assert state == {}


class _StubModel:
    class simulation:
        @staticmethod
        def configure_assurance_rule(**kwargs):
            pass

    @staticmethod
    def get_constituents():
        return []


class _FailingVeneer:
    model = _StubModel()

    def drop_all_runs(self):
        pass

    def configure_recording(self, **kwargs):
        pass

    def data_sources(self):
        return [FULL, SHORT]

    def run_model(self, **kwargs):
        raise ConnectionError('Connection aborted')


def test_run_failure_raises_simulation_failed_with_period_context():
    with tempfile.TemporaryDirectory() as d:
        extractor = ec.SourceExtractor(_FailingVeneer(), d, progress=lambda *a: None)
        extractor.veneer_state = {
            'crash': {'line': 'Failure on Port 9879', 'context': ['Failure on Port 9879']},
            'log_path': os.path.join(d, 'veneer.log'),
        }
        with pytest.raises(ec.SimulationFailedError) as err:
            extractor.extract_source_results(start='01/07/1986', end='30/06/2023')
        msg = str(err.value)
        assert '01/07/1986' in msg and '30/06/2023' in msg
        assert 'Cropping Data' in msg
        assert 'Failure on Port 9879' in msg
        assert isinstance(err.value.__cause__, ConnectionError)


def test_monthly_series_cover_their_last_month():
    monthly = {'Name': 'USLE Data', 'Items': [{'Name': 'Default Input Set', 'Details': [
        {'Name': 'C-Factor', 'TimeSeries': {'StartDate': '01/01/1970 00:00:00',
                                            'EndDate': '06/01/2023 00:00:00', 'TimeStep': 'Monthly'}}]}]}
    assert ec.common_data_period([monthly]) == (datetime(1970, 1, 1), datetime(2023, 6, 30))
    assert ec.period_coverage_issues([monthly], datetime(1986, 7, 1), datetime(2023, 6, 30)) == []


def test_narrowed_time_period():
    req = (datetime(1986, 7, 1), datetime(2023, 6, 30))
    assert ec.narrowed_time_period([FULL, SHORT], *req) == (datetime(1993, 7, 1), datetime(2023, 6, 30))
    assert ec.narrowed_time_period([FULL], *req) is None              # nothing to narrow
    assert ec.narrowed_time_period([SHORT], datetime(1980, 1, 1), datetime(1990, 1, 1)) is None  # empty
    assert ec.narrowed_time_period([], *req) is None


class _PeriodConverter:
    '''Stands in for a SourceExtractor: runs fail unless they start on or after 1993/07/01.'''
    calls = []

    def __init__(self, v, dest, progress=None):
        self.v = v
        self.data_sources = [FULL, SHORT]

    def extract_source_config(self):
        pass

    def extract_source_results(self, batches, start_batch, before_batch, start=None, end=None):
        type(self).calls.append((start, end, start_batch, self.v))
        if ec._parse_run_date(start) < datetime(1993, 7, 1):
            issues = ec.period_coverage_issues(self.data_sources, ec._parse_run_date(start),
                                               ec._parse_run_date(end))
            raise ec.SimulationFailedError('failed', start=start, end=end, batch=2, period_issues=issues)


class _Client:
    def scenario_info(self):
        return {}


def _run_extract(d, **kwargs):
    starts = []

    def start():
        starts.append(_Client())
        return starts[-1]

    ec._extract(_PeriodConverter, 'm', 'm.rsproj', d, None, start, lambda: None, {},
                timeperiod=['1986/07/01', '2023/06/30'], **kwargs)
    return starts


def test_auto_time_period_narrows_and_reruns_every_batch():
    _PeriodConverter.calls = []
    with tempfile.TemporaryDirectory() as d:
        starts = _run_extract(d, autotimeperiod=True)
        calls = _PeriodConverter.calls
        assert [(c[0], c[1], c[2]) for c in calls] == [
            ('01/07/1986', '30/06/2023', -1), ('01/07/1993', '30/06/2023', 0)]
        assert len(starts) == 2 and calls[1][3] is starts[1]   # on a fresh Veneer
        with open(os.path.join(d, ec.RUN_PERIOD_FN)) as fp:
            recorded = ec.json.load(fp)
        assert recorded['requested'] == ['1986-07-01', '2023-06-30']
        assert recorded['used'] == ['1993-07-01', '2023-06-30']
        assert recorded['narrowed'] and 'batch 3' in recorded['reason']

        # A continued run keeps to the narrowed period
        with open(os.path.join(d, 'progress.txt'), 'w') as fp:
            fp.write('5\n')
        _PeriodConverter.calls = []
        _run_extract(d, **{'continue': True})
        assert [(c[0], c[2]) for c in _PeriodConverter.calls] == [('01/07/1993', 5)]


def test_without_auto_time_period_the_failure_stands():
    _PeriodConverter.calls = []
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ec.SimulationFailedError):
            _run_extract(d)
        assert len(_PeriodConverter.calls) == 1
        with open(os.path.join(d, ec.RUN_PERIOD_FN)) as fp:
            assert ec.json.load(fp)['narrowed'] is False
