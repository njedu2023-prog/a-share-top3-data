import io
import urllib.error
from unittest.mock import patch, MagicMock
import pytest
from orchestrator import top10_chain_orchestrator as m


def test_get_502_recovers_without_dispatch():
    response = MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = b'{"status":"in_progress"}'
    response.headers = {'content-type': 'application/json'}
    error = urllib.error.HTTPError(m.API, 502, 'Bad Gateway', {}, io.BytesIO())
    with patch.object(m.urllib.request, 'urlopen', side_effect=[error, response]) as send, patch.object(m.time, 'sleep') as sleep:
        assert m.request(m.API)['status'] == 'in_progress'
        assert send.call_count == 2
        sleep.assert_called_once_with(2)


@pytest.mark.parametrize('method,code,count', [('POST',502,1),('GET',403,1),('GET',502,4)])
def test_unsafe_or_exhausted_requests_fail(method, code, count):
    error = urllib.error.HTTPError(m.API, code, 'error', {}, io.BytesIO())
    with patch.object(m.urllib.request, 'urlopen', side_effect=error) as send, patch.object(m.time, 'sleep'):
        with pytest.raises(urllib.error.HTTPError):
            m.request(m.API, method=method)
        assert send.call_count == count


@pytest.mark.parametrize('csv,valid', [('trade_date,run_id\n20261012,42\n',True),('trade_date,run_id\n20261009,42\n',False),('trade_date,run_id\n20261012,41\n',False),('trade_date,run_id\n',False)])
def test_top10_reuse_requires_exact_date_and_success_identity(csv, valid):
    run = {'id':42, 'html_url':'https://example.invalid/42'}
    with patch.object(m, 'top10_daily_successes', return_value=[run]), patch.object(m, 'gh', return_value={'commit': {'sha': 'a' * 40}}), patch.object(m, 'get_text', return_value=csv), patch.object(m, 'dispatch') as dispatch:
        if valid:
            assert m.completed_daily_stage(m.TOP10_REPO,m.TOP10_WF,'token','20261012') == run
        else:
            with pytest.raises(m.ChainError, match='refusing duplicate'):
                m.completed_daily_stage(m.TOP10_REPO,m.TOP10_WF,'token','20261012')
        dispatch.assert_not_called()


def test_reuse_decision_does_not_depend_on_premium():
    run = {'id':43,'html_url':'https://example.invalid/43'}
    with patch.object(m,'recent_success',return_value=run), patch.object(m,'decision_dashboard_data_status',return_value=(True,'')), patch.object(m,'decision_report_for_signal',return_value='report'), patch.object(m,'chain_outputs_status',side_effect=AssertionError('Premium must not gate stage reuse')):
        assert m.completed_daily_stage(m.DECISION_REPO,m.DECISION_WF,'token','20261012') == run


def test_absent_success_allows_normal_execution():
    with patch.object(m,'top10_daily_successes',return_value=[]):
        assert m.completed_daily_stage(m.TOP10_REPO,m.TOP10_WF,'token','20261012') is None

HEAD = 'a' * 40


def _missing(code=404):
    return urllib.error.HTTPError('https://example.invalid', code, 'missing', {}, io.BytesIO())


def _completed(run_id):
    return {'id': run_id, 'status': 'completed', 'conclusion': 'success', 'created_at': '2026-12-15T08:30:00Z', 'html_url': f'https://example.invalid/{run_id}'}


def test_late_prior_day_run_does_not_block_missing_today():
    old = _completed(49501763898)
    csv = 'trade_date,run_id\n20261214,49501763898\n'
    with patch.object(m, 'top10_daily_successes', return_value=[old]), patch.object(m, 'gh', return_value={'commit': {'sha': HEAD}}), patch.object(m, 'get_text', side_effect=[_missing(), csv, csv]) as read:
        assert m.completed_daily_stage(m.TOP10_REPO, m.TOP10_WF, 'token', '20261215') is None
        assert [c.args[0] for c in read.call_args_list] == [f'https://raw.githubusercontent.com/{m.TOP10_REPO}/{HEAD}/outputs/decisio/pred_decisio_{d}.csv' for d in ['20261215', 'latest', '20261214']]


@pytest.mark.parametrize('latest,dated,runs', [
    ('trade_date,run_id\n20261215,42\n', 'trade_date,run_id\n20261215,42\n', [42]),
    ('trade_date,run_id\n20261214,43\n', 'trade_date,run_id\n20261214,43\n', [42]),
    ('trade_date,run_id\n20261214,42\n', 'trade_date,run_id\n20261214,41\n', [42]),
    ('trade_date,run_id\n20261214,42\n', 'trade_date,run_id\n20261214,42\n', [42,43]),
    ('trade_date,run_id\n', 'trade_date,run_id\n', [42]),
    ('trade_date,run_id\n20261214,42\n20261213,42\n', '', [42]),
    ('trade_date,run_id\n20261214,42,extra\n', '', [42]),
])
def test_missing_today_does_not_allow_unknown_or_same_day_success(latest, dated, runs):
    with patch.object(m, 'top10_daily_successes', return_value=[_completed(i) for i in runs]), patch.object(m, 'gh', return_value={'commit': {'sha': HEAD}}), patch.object(m, 'get_text', side_effect=[_missing(), latest, dated]):
        with pytest.raises(m.ChainError, match='refusing duplicate'):
            m.completed_daily_stage(m.TOP10_REPO, m.TOP10_WF, 'token', '20261215')


@pytest.mark.parametrize('code', [401, 403, 429, 500, 502])
def test_non_404_output_errors_never_allow_dispatch(code):
    with patch.object(m, 'top10_daily_successes', return_value=[_completed(42)]), patch.object(m, 'gh', return_value={'commit': {'sha': HEAD}}), patch.object(m, 'get_text', side_effect=_missing(code)) as read:
        with pytest.raises(urllib.error.HTTPError):
            m.completed_daily_stage(m.TOP10_REPO, m.TOP10_WF, 'token', '20261215')
        assert read.call_count == 1


def test_today_output_binds_earlier_success_even_when_newer_run_is_for_old_day():
    old, today = _completed(43), _completed(42)
    with patch.object(m, 'top10_daily_successes', return_value=[old, today]), patch.object(m, 'gh', return_value={'commit': {'sha': HEAD}}), patch.object(m, 'get_text', return_value='trade_date,run_id\n20261215,42\n'):
        assert m.completed_daily_stage(m.TOP10_REPO, m.TOP10_WF, 'token', '20261215') == today


def test_success_inventory_is_paginated():
    first = [_completed(i) for i in range(100)]
    with patch.object(m, 'gh', side_effect=[{'total_count': 101, 'workflow_runs': first}, {'total_count': 101, 'workflow_runs': [_completed(100)]}]) as read:
        assert len(m.top10_daily_successes(m.TOP10_REPO, m.TOP10_WF, 'token', m.parse_time('2026-12-15T07:00:00Z'))) == 101
        assert '&page=2' in read.call_args_list[1].args[0]


@pytest.mark.parametrize('payload', [
    {'total_count': 2, 'workflow_runs': [_completed(42)]},
    {'total_count': 2, 'workflow_runs': [_completed(42), _completed(42)]},
    {'total_count': 1, 'workflow_runs': [{**_completed(42), 'conclusion': 'failure'}]},
    {'total_count': 1, 'workflow_runs': [{**_completed(42), 'created_at': '2026-12-14T07:00:00Z'}]},
    {'workflow_runs': []},
])
def test_incomplete_or_invalid_inventory_refuses_duplicate(payload):
    with patch.object(m, 'gh', return_value=payload):
        with pytest.raises(m.ChainError, match='refusing duplicate'):
            m.top10_daily_successes(m.TOP10_REPO, m.TOP10_WF, 'token', m.parse_time('2026-12-15T07:00:00Z'))
