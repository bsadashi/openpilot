#!/usr/bin/env python3
"""
Shadow-mode autospeed: compare what openpilot's end-to-end policy wanted to do longitudinally
with what the car actually did, on a drive where the car's own cruise control (or the driver)
owned longitudinal control.

  ./shadow_long.py "<dongle_id>|<route_name>"            # whole route, rlogs
  ./shadow_long.py "<dongle_id>|<route_name>/2:5"        # segments 2-4
  ./shadow_long.py --demo                                # comma's demo route

Writes a PNG plot, an events CSV and a summary JSON to ./shadow_reports/.
modelV2 is not in qlogs, so this needs rlogs: upload them for the route from comma connect.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from openpilot.tools.shadow_long.analysis import PLAN_SOURCES, ShadowLog, find_events, hold_interp, summarize

DEMO_ROUTE = "5beb9b58bd12b691|0000010a--a51155e496"  # same route as replay --demo
KPH_TO_MS = 1 / 3.6


def load(identifier: str) -> ShadowLog:
  from openpilot.tools.lib.logreader import LogReader

  series: dict[str, list] = {k: [] for k in (
    'cs_t', 'v_ego', 'a_ego', 'v_cruise', 'gas', 'brake',
    'md_t', 'a_policy', 'stop', 'p_brake', 'p_gas',
    'lp_t', 'a_plan', 'src',
    'sd_t', 'engaged',
    'rs_t', 'lead', 'd_rel',
  )}
  car_params = None
  for m in LogReader(identifier, sort_by_time=True):
    w = m.which()
    t = m.logMonoTime * 1e-9
    if w == 'carState':
      cs = m.carState
      series['cs_t'].append(t)
      series['v_ego'].append(cs.vEgo)
      series['a_ego'].append(cs.aEgo)
      series['v_cruise'].append(cs.vCruise * KPH_TO_MS if 0 < cs.vCruise < 255 else np.nan)
      series['gas'].append(cs.gasPressed)
      series['brake'].append(cs.brakePressed)
    elif w == 'modelV2':
      md = m.modelV2
      dp = md.meta.disengagePredictions
      series['md_t'].append(t)
      series['a_policy'].append(md.action.desiredAcceleration)
      series['stop'].append(md.action.shouldStop)
      series['p_brake'].append(dp.brakeDisengageProbs[0] if len(dp.brakeDisengageProbs) else np.nan)
      series['p_gas'].append(dp.gasDisengageProbs[0] if len(dp.gasDisengageProbs) else np.nan)
    elif w == 'longitudinalPlan':
      lp = m.longitudinalPlan
      series['lp_t'].append(t)
      series['a_plan'].append(lp.aTarget)
      series['src'].append(int(lp.longitudinalPlanSource.raw))
    elif w == 'selfdriveState':
      series['sd_t'].append(t)
      series['engaged'].append(m.selfdriveState.enabled)
    elif w == 'radarState':
      lead = m.radarState.leadOne
      series['rs_t'].append(t)
      series['lead'].append(lead.present)
      series['d_rel'].append(lead.dRel if lead.present else np.nan)
    elif w == 'carParams' and car_params is None:
      car_params = m.carParams

  if not series['md_t']:
    raise SystemExit("No modelV2 messages found. modelV2 is only in rlogs: upload the rlogs for this route from comma connect.")

  t = np.asarray(series['md_t'])
  t0 = t[0]

  def a(key, src_t, default=0.0):
    return hold_interp(np.asarray(series[src_t]) - t0, np.asarray(series[key]), t - t0, default=default)

  meta = {'route': identifier}
  if car_params is not None:
    meta['car'] = str(car_params.carFingerprint)
    meta['openpilot_longitudinal'] = bool(car_params.openpilotLongitudinalControl)

  return ShadowLog(
    t=t - t0,
    v_ego=a('v_ego', 'cs_t'), a_ego=a('a_ego', 'cs_t'), v_cruise=a('v_cruise', 'cs_t', default=np.nan),
    a_policy=np.asarray(series['a_policy'], dtype=float), policy_should_stop=np.asarray(series['stop'], dtype=bool),
    a_plan=a('a_plan', 'lp_t'), plan_source=a('src', 'lp_t').astype(int),
    engaged=a('engaged', 'sd_t', default=False).astype(bool),
    gas_pressed=a('gas', 'cs_t', default=False).astype(bool), brake_pressed=a('brake', 'cs_t', default=False).astype(bool),
    lead_present=a('lead', 'rs_t', default=False).astype(bool), lead_d_rel=a('d_rel', 'rs_t', default=np.nan),
    brake_disengage_prob_2s=np.asarray(series['p_brake'], dtype=float),
    gas_disengage_prob_2s=np.asarray(series['p_gas'], dtype=float),
    meta=meta,
  )


def plot(log: ShadowLog, events, fn: Path) -> None:
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  fig, ax = plt.subplots(4, 1, figsize=(16, 13), sharex=True, gridspec_kw={'height_ratios': [2, 3, 1, 1.5]})

  ax[0].plot(log.t, log.v_ego, label='v_ego')
  ax[0].plot(log.t, log.v_cruise, '--', label='set speed')
  ax[0].set_ylabel('speed (m/s)')

  ax[1].plot(log.t, log.a_ego, label='a_ego (car)', color='k', lw=1)
  ax[1].plot(log.t, log.a_policy, label='a_policy (modelV2.action)', alpha=.8)
  ax[1].plot(log.t, log.a_plan, label='a_plan (longitudinalPlan.aTarget)', alpha=.8)
  stop_t = log.t[log.policy_should_stop & (log.v_ego > 3.0)]
  if stop_t.size:
    ax[1].scatter(stop_t, np.full(stop_t.size, -3.5), s=4, color='r', label='policy shouldStop')
  ax[1].set_ylabel('accel (m/s²)')
  ax[1].set_ylim(-4, 2.5)

  ax[2].step(log.t, log.plan_source, where='post', label='longitudinalPlanSource (min of candidates)')
  ax[2].set_yticks(range(len(PLAN_SOURCES)), PLAN_SOURCES)
  ax[2].set_ylabel('plan source')

  ax[3].plot(log.t, log.brake_disengage_prob_2s, label='p(brake disengage, 2 s)')
  ax[3].plot(log.t, log.gas_disengage_prob_2s, label='p(gas disengage, 2 s)')
  ax[3].fill_between(log.t, 0, 1, where=log.engaged, color='g', alpha=.08, step='post', label='engaged')
  ax[3].set_ylabel('probability')
  ax[3].set_xlabel('time since route start (s)')

  colors = {'policy_brakes_harder': 'r', 'policy_accels_harder': 'b', 'policy_wants_stop': 'm',
            'driver_brake': 'k', 'driver_gas': 'y'}
  for ev in events:
    for a in ax:
      a.axvspan(ev.t_start, max(ev.t_end, ev.t_start + 0.2), color=colors.get(ev.kind, 'gray'), alpha=.12)

  for a in ax:
    a.grid(alpha=.3)
    a.legend(loc='upper right', fontsize=8)
  title = (f"shadow-mode longitudinal: {log.meta.get('route', '')}  car={log.meta.get('car', '?')}  " +
           f"openpilot long={log.meta.get('openpilot_longitudinal', '?')}")
  fig.suptitle(title)
  fig.tight_layout()
  fig.savefig(fn, dpi=110)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('route', nargs='?', help='route or segment range, e.g. "<dongle_id>|<route_name>/2:5"')
  parser.add_argument('--demo', action='store_true', help='use comma\'s demo route')
  parser.add_argument('--out', type=Path, default=Path('shadow_reports'))
  parser.add_argument('--brake-margin', type=float, default=1.0, help='m/s², policy below a_ego by this much counts')
  parser.add_argument('--min-duration', type=float, default=0.5, help='s, shortest event kept')
  args = parser.parse_args()
  if not args.route and not args.demo:
    parser.error('give a route or --demo')

  identifier = DEMO_ROUTE if args.demo else args.route
  log = load(identifier)
  events = find_events(log, brake_margin=args.brake_margin, min_duration=args.min_duration)
  summary = summarize(log) | log.meta

  args.out.mkdir(parents=True, exist_ok=True)
  stem = identifier.replace('/', '_').replace('|', '_')
  plot(log, events, args.out / f'{stem}.png')
  with open(args.out / f'{stem}_events.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['kind', 't_start_s', 't_end_s', 'duration_s', 'v_ego_mps', 'peak_a_policy_minus_a_ego', 'note'])
    for ev in events:
      w.writerow([ev.kind, f'{ev.t_start:.2f}', f'{ev.t_end:.2f}', f'{ev.duration:.2f}', f'{ev.v_ego:.1f}', f'{ev.peak_delta:.2f}', ev.note])
  (args.out / f'{stem}_summary.json').write_text(json.dumps(summary, indent=2))

  print(json.dumps(summary, indent=2))
  print(f'\n{len(events)} events:')
  for ev in events:
    print(f'  {ev.t_start:8.1f}s  {ev.kind:22s} v={ev.v_ego:5.1f} m/s  peak Δa={ev.peak_delta:+.2f}  {ev.note}')
  print(f'\nwrote {args.out}/{stem}.png, _events.csv, _summary.json')
  print('Open the times above in replay to see the video: openpilot/tools/replay/replay "<route>" then seek.')


if __name__ == '__main__':
  main()
