"""
Shadow-mode longitudinal analysis.

Pure numpy: no capnp, no openpilot imports, so it can be unit tested without a build.
Everything here works on a ShadowLog, which shadow_long.py fills from an rlog.

Signals compared, all at modelV2 rate (20 Hz):
  a_policy   modelV2.action.desiredAcceleration   what the driving policy wants (end-to-end)
  a_plan     longitudinalPlan.aTarget              min(MPC on radar, cruise, policy) after arbitration
  a_ego      carState.aEgo                         what the car actually did (stock ACC or the driver)
"""
from dataclasses import dataclass, field

import numpy as np

# plannerd's LongitudinalPlanSource enum (openpilot/cereal/log.capnp)
PLAN_SOURCES = ('cruise', 'lead0', 'lead1', 'lead2', 'e2e')


@dataclass
class ShadowLog:
  t: np.ndarray                # s, modelV2 timestamps relative to route start
  v_ego: np.ndarray            # m/s
  a_ego: np.ndarray            # m/s^2
  v_cruise: np.ndarray         # m/s, set speed (from the car's cruise control when it owns longitudinal)
  a_policy: np.ndarray         # m/s^2
  policy_should_stop: np.ndarray  # bool
  a_plan: np.ndarray           # m/s^2
  plan_source: np.ndarray      # int, index into PLAN_SOURCES
  engaged: np.ndarray          # bool, selfdriveState.enabled
  gas_pressed: np.ndarray      # bool
  brake_pressed: np.ndarray    # bool
  lead_present: np.ndarray     # bool, radarState.leadOne.present
  lead_d_rel: np.ndarray       # m
  brake_disengage_prob_2s: np.ndarray  # modelV2.meta.disengagePredictions.brakeDisengageProbs[0]
  gas_disengage_prob_2s: np.ndarray    # modelV2.meta.disengagePredictions.gasDisengageProbs[0]
  meta: dict = field(default_factory=dict)

  def __len__(self) -> int:
    return len(self.t)


@dataclass
class Event:
  kind: str
  t_start: float
  t_end: float
  v_ego: float            # m/s at start
  peak_delta: float       # m/s^2, most negative (or positive) a_policy - a_ego in the window
  note: str = ''

  @property
  def duration(self) -> float:
    return self.t_end - self.t_start


def hold_interp(t_src: np.ndarray, x_src: np.ndarray, t_dst: np.ndarray, default=0.0) -> np.ndarray:
  """Zero-order hold: for each t_dst, the last x_src at or before it (default before the first sample)."""
  t_src = np.asarray(t_src)
  x_src = np.asarray(x_src)
  if len(t_src) == 0:
    return np.full(len(t_dst), default, dtype=float if not isinstance(default, bool) else bool)
  idx = np.searchsorted(t_src, t_dst, side='right') - 1
  out = x_src[np.clip(idx, 0, len(x_src) - 1)].copy()
  if out.dtype == bool:
    out[idx < 0] = bool(default)
  else:
    out = out.astype(float)
    out[idx < 0] = default
  return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
  """[start, end) index pairs of consecutive True runs."""
  mask = np.asarray(mask, dtype=bool)
  if not mask.any():
    return []
  d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
  return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def find_events(log: ShadowLog, brake_margin: float = 1.0, accel_margin: float = 1.0,
                min_duration: float = 0.5, min_speed: float = 3.0) -> list[Event]:
  """
  Moments worth looking at on video:
    policy_brakes_harder  a_policy < a_ego - brake_margin for >= min_duration
    policy_accels_harder  a_policy > a_ego + accel_margin for >= min_duration
    policy_wants_stop     policy shouldStop while v_ego > min_speed for >= min_duration
    driver_brake / driver_gas  rising edge of a pedal while openpilot is engaged
  Only samples with v_ego > min_speed count for the first three.
  """
  events: list[Event] = []
  if len(log) < 2:
    return events
  dt = float(np.median(np.diff(log.t)))
  min_n = max(1, int(round(min_duration / dt)))
  moving = log.v_ego > min_speed
  delta = log.a_policy - log.a_ego

  for kind, mask, pick in (
    ('policy_brakes_harder', moving & (delta < -brake_margin), np.min),
    ('policy_accels_harder', moving & (delta > accel_margin), np.max),
    ('policy_wants_stop', moving & log.policy_should_stop, np.min),
  ):
    for s, e in _runs(mask):
      if e - s >= min_n:
        events.append(Event(kind, float(log.t[s]), float(log.t[e - 1]), float(log.v_ego[s]), float(pick(delta[s:e]))))

  for kind, pedal, prob in (('driver_brake', log.brake_pressed, log.brake_disengage_prob_2s),
                            ('driver_gas', log.gas_pressed, log.gas_disengage_prob_2s)):
    rising = np.flatnonzero(pedal[1:] & ~pedal[:-1] & log.engaged[:-1]) + 1
    for i in rising:
      # the model's predicted probability of this disengagement, 2 s ahead, averaged over the 2 s before it
      w = (log.t >= log.t[i] - 2.0) & (log.t < log.t[i])
      p = float(np.mean(prob[w])) if w.any() else float('nan')
      events.append(Event(kind, float(log.t[i]), float(log.t[i]), float(log.v_ego[i]), float(delta[i]),
                          note=f'mean predicted p(2 s) before = {p:.2f}'))

  return sorted(events, key=lambda ev: ev.t_start)


def summarize(log: ShadowLog, min_speed: float = 3.0) -> dict:
  """Error statistics of a_policy and a_plan against a_ego, and how often each plan source won."""
  moving = log.v_ego > min_speed
  out: dict = {
    'duration_s': float(log.t[-1] - log.t[0]) if len(log) else 0.0,
    'moving_s': float(np.sum(moving)) * (float(np.median(np.diff(log.t))) if len(log) > 1 else 0.0),
    'engaged_fraction': float(np.mean(log.engaged)) if len(log) else 0.0,
  }
  for name, a in (('policy', log.a_policy), ('plan', log.a_plan)):
    err = (a - log.a_ego)[moving]
    out[f'{name}_minus_ego'] = {
      'mean': float(np.mean(err)) if err.size else float('nan'),
      'rmse': float(np.sqrt(np.mean(err ** 2))) if err.size else float('nan'),
      'p05': float(np.percentile(err, 5)) if err.size else float('nan'),
      'p95': float(np.percentile(err, 95)) if err.size else float('nan'),
    }
  src = log.plan_source[moving]
  out['plan_source_share'] = {s: float(np.mean(src == i)) if src.size else 0.0 for i, s in enumerate(PLAN_SOURCES)}
  return out
