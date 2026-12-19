import numpy as np

from openpilot.tools.shadow_long.analysis import PLAN_SOURCES, ShadowLog, find_events, hold_interp, summarize


def make_log(n=400, dt=0.05, **overrides) -> ShadowLog:
  t = np.arange(n) * dt
  base = {
    't': t, 'v_ego': np.full(n, 15.0), 'a_ego': np.zeros(n), 'v_cruise': np.full(n, 20.0),
    'a_policy': np.zeros(n), 'policy_should_stop': np.zeros(n, bool), 'a_plan': np.zeros(n),
    'plan_source': np.zeros(n, int), 'engaged': np.ones(n, bool), 'gas_pressed': np.zeros(n, bool),
    'brake_pressed': np.zeros(n, bool), 'lead_present': np.zeros(n, bool), 'lead_d_rel': np.full(n, np.nan),
    'brake_disengage_prob_2s': np.zeros(n), 'gas_disengage_prob_2s': np.zeros(n),
  }
  base.update(overrides)
  return ShadowLog(**base)


def test_hold_interp_is_zero_order_hold():
  out = hold_interp(np.array([1.0, 2.0]), np.array([10.0, 20.0]), np.array([0.5, 1.0, 1.5, 2.5]), default=-1.0)
  np.testing.assert_array_equal(out, [-1.0, 10.0, 10.0, 20.0])


def test_hold_interp_bool_default():
  out = hold_interp(np.array([1.0]), np.array([True]), np.array([0.0, 1.0]), default=False)
  assert out.dtype == bool
  np.testing.assert_array_equal(out, [False, True])


def test_no_events_when_policy_matches_car():
  assert find_events(make_log()) == []


def test_policy_brakes_harder_needs_min_duration():
  a = np.zeros(400)
  a[100:105] = -2.0   # 0.25 s, too short
  a[200:240] = -2.5   # 2.0 s
  events = find_events(make_log(a_policy=a))
  assert [e.kind for e in events] == ['policy_brakes_harder']
  ev = events[0]
  assert np.isclose(ev.t_start, 10.0) and np.isclose(ev.t_end, 11.95)
  assert np.isclose(ev.peak_delta, -2.5)


def test_slow_samples_are_ignored():
  a = np.full(400, -3.0)
  assert find_events(make_log(a_policy=a, v_ego=np.full(400, 1.0))) == []


def test_policy_wants_stop():
  stop = np.zeros(400, bool)
  stop[50:80] = True
  events = find_events(make_log(policy_should_stop=stop))
  assert [e.kind for e in events] == ['policy_wants_stop']


def test_driver_brake_reports_prior_prediction():
  brake = np.zeros(400, bool)
  brake[300:] = True
  p = np.zeros(400)
  p[260:300] = 0.6
  events = find_events(make_log(brake_pressed=brake, brake_disengage_prob_2s=p))
  assert [e.kind for e in events] == ['driver_brake']
  assert '0.60' in events[0].note


def test_driver_pedal_ignored_when_disengaged():
  gas = np.zeros(400, bool)
  gas[300:] = True
  assert find_events(make_log(gas_pressed=gas, engaged=np.zeros(400, bool))) == []


def test_summarize_source_share_and_error():
  src = np.zeros(400, int)
  src[:100] = PLAN_SOURCES.index('e2e')
  s = summarize(make_log(plan_source=src, a_policy=np.full(400, -0.5)))
  assert np.isclose(s['plan_source_share']['e2e'], 0.25)
  assert np.isclose(s['policy_minus_ego']['mean'], -0.5)
  assert np.isclose(s['policy_minus_ego']['rmse'], 0.5)
