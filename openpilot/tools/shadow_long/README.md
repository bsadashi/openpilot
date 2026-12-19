# Shadow-mode autospeed

Compare what openpilot's end-to-end driving policy wanted to do with speed against what the car actually did, on drives where the car's own cruise control (or you) controlled speed.

On cars where openpilot does not control longitudinal (for example a Tesla on a release branch, where openpilot longitudinal is an alpha toggle on non-release branches only), modeld still runs the policy every frame and plannerd still runs its arbitration. Nothing reaches the actuators, so every drive is a free shadow-mode test.

## Signals

| Name | Source | Meaning |
| --- | --- | --- |
| `a_policy` | `modelV2.action.desiredAcceleration` | The policy's acceleration at `action_t` (actuator delay ahead) |
| `a_plan` | `longitudinalPlan.aTarget` | `min(MPC on radar leads, cruise, policy)` after arbitration |
| plan source | `longitudinalPlan.longitudinalPlanSource` | Which candidate won the `min()` |
| `a_ego` | `carState.aEgo` | What the car did |
| p(disengage, 2 s) | `modelV2.meta.disengagePredictions` | The model's own estimate that you will brake or press gas within 2 s |

Without openpilot longitudinal, plannerd's MPC runs on radar only and is reset to `vEgo`/`aEgo` whenever openpilot is not engaged, so `a_plan` is most meaningful while engaged.

## Events it flags

- `policy_brakes_harder`: `a_policy` below `a_ego` by more than 1 m/s² for at least 0.5 s
- `policy_accels_harder`: the reverse
- `policy_wants_stop`: the policy's `shouldStop` while moving above 3 m/s (red lights, stop signs)
- `driver_brake` / `driver_gas`: you pressed a pedal while engaged, with the model's mean predicted probability of that in the 2 s before

## Run it

1. Drive a 20 to 30 minute route with traffic lights and curves, openpilot engaged for steering.
2. In comma connect, open the route and upload its full logs. `modelV2` is not in qlogs, so rlogs are required.
3. On your PC, from the repo root after `tools/op.sh setup`:

```sh
python3 openpilot/tools/lib/auth.py                               # once
openpilot/tools/shadow_long/shadow_long.py "<dongle_id>|<route_name>"
openpilot/tools/shadow_long/shadow_long.py "<dongle_id>|<route_name>/3:6"   # segments 3-5 only
```

Output goes to `./shadow_reports/`: a four-panel PNG, an events CSV and a summary JSON. Then open the flagged times in replay and look at the video:

```sh
openpilot/tools/replay/replay "<dongle_id>|<route_name>"
```

## Questions to answer

1. Where did the policy want to brake earlier or harder than the car's cruise control, and was it right?
2. How often does `e2e` win the `min()` arbitration, and where does radar (`lead0`) take over?
3. Do the disengage probabilities rise before you actually took over?

## Tests

`analysis.py` has no openpilot or capnp dependencies:

```sh
pytest openpilot/tools/shadow_long/tests
```
