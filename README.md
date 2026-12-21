# Plane RL: take off, fly the circuit, land

A small fixed-wing UAV (think a 2.5 kg foam trainer) learns to fly in simulation with PPO:
it takes off from the runway, flies **a fixed, pre-drawn route** (an airfield traffic pattern),
holds altitude and heading in wind, then lands back on the same runway.

The route is fixed. No targets, no camera, the plane reacts to nothing; it just follows the line.

```
          downwind  <-----------------------------
         |                                        ^
    base |                                        | crosswind
         v                                        |
          final --> [=== runway ===] --> upwind ---
                       ^ takeoff starts here
```

**You do the training.** This repo has no trained model and no "I got this much success" result.
I only wrote the simulator, the reward function and the scripts, and checked that they run with a short smoke test
(those test models were deleted). The numbers are yours to produce.

---

## First, honestly: what this is and what it is not

- **The physics is simplified.** It is not a full 6-degree-of-freedom flight model (no moments of inertia, no control
  surface aerodynamics). It is a "point mass with attitude": lift/drag depend on angle of attack and airspeed, **there is
  stall**, bank angle makes it turn (and costs lift), plus thrust, gravity, wind + gusts, wheel friction on the runway,
  takeoff and touchdown. It is built this way so it runs thousands of steps per second on a laptop CPU.
- **RL learns the "pilot", not the servos.** The policy outputs 3 things: desired angle of attack, desired bank,
  desired throttle. An inner loop that tracks these with a small lag is already in place. Real autopilots are split
  the same way (even ArduPilot keeps the inner loop separate). Learning from raw aileron/elevator deflections is much
  harder and much slower.
- **Landing is hard.** Takeoff and straight flight are relatively easy. Landing is the hardest part of this project for
  RL: holding the glide slope, flaring close to the ground for a soft touchdown, aligning the nose with the runway in a
  crosswind. Failed landings with wind on are normal. Solving that is your real job.
- **This will not fly a real plane.** The sim-to-real gap is huge. This project is for understanding RL and flight
  control. The road to a real aircraft: a sim with real physics (JSBSim / ArduPilot SITL), domain randomization, and
  always a safety pilot + a classic autopilot fallback.

---

## Setup (5 min, once)

This repo is standalone. It uses the same libraries as rover-rl, so you can reuse that venv:
```bash
cd ~/Coding:Projects/AIML/UYGULAMA/plane-rl
source ~/.venvs/rover/bin/activate     # the venv lives OUTSIDE the folder because of the ":" in "Coding:Projects"
pip install -r requirements.txt        # fast if already installed
pytest -q                              # 13 passed = physics and tasks are sound
```
Starting fresh? Create a venv first: `python3 -m venv ~/.venvs/plane && source ~/.venvs/plane/bin/activate`.

---

## M0: Watch before training anything (10 min)

```bash
python src/viewer.py          # opens http://localhost:8001 (the rover viewer uses 8000)
```
There is no trained run yet, so the pilot defaults to the **classic autopilot**. Set the task to `mission` and
press "New episode". You will watch this plane take off, fly the circuit and land.

This classic autopilot is `src/plane/autopilot.py`: a few P controllers and a few `if`s. No learning. It has two jobs:
1. It proves every task is **flyable** in this sim. If RL fails, the problem is the training, not the physics.
2. **It is the baseline you have to beat.** Saying "I used ML" is not enough; you will measure whether it beats the classic solution.

Switch the pilot to `random`: random stick inputs lose the plane immediately. That is where RL starts.

Set wind to 5 and gust to 1 and watch the autopilot again. In wind, even the classic autopilot sometimes misses the landing. Take notes.

---

## The 5 words of RL, in this project

| Word | Here |
|---|---|
| **Observation** | 21 numbers each step (`src/plane/env.py`, `_obs`): on the ground or not, height, vertical speed, airspeed error, **altitude error** (vs. the altitude the route wants), **track error** (sin/cos), **cross-track error** (distance off the line), bank, angle of attack, throttle, flight path angle, distance to the end of the leg, direction of the next turn, phase (takeoff/circuit/landing), previous action, angle between nose and line (the "crab" in a crosswind). The plane does not see the map; it only knows "where am I relative to the line". |
| **Action** | 3 numbers in [-1, 1]: angle of attack command (nose up/down), bank command (nose wheel on the ground), throttle. |
| **Reward** | Every step: + for each meter of progress along the route, − for cross-track error / altitude error / airspeed error / jerky stick movements / stall. +2 when a leg ends, +50 when the mission ends, more than +50 for a good landing (the softer and more centered, the more). Crash −50, losing the route −30, hard landing −10. The weights are `DEFAULTS` in `env.py`. |
| **Episode** | One attempt: until success, crash, getting lost or timeout (cruise 60 s, mission 320 s). |
| **Policy** | A 128x128 neural network: 21 numbers in, 3 numbers out. |

**Why the same observation for every task?** Because a network trained on one task can be **continued** on the next
(`--init`). Teaching straight flight first, then turns, then landing is called **curriculum learning**.
Like teaching a kid to walk before running.

**Termination conditions** (`env.py`, inside `step`): touching down off the runway or sinking faster than 3 m/s = crash.
Passing the end of the runway on final without touching it = "overshot". Drifting 200 m off the line = lost.

---

## M1: Stable flight (stage 1)

```bash
python src/train.py --name s1_cruise --task cruise --steps 300000
```
Task: a long straight line in a random direction at a random altitude. The plane starts slightly off the line,
pointing a bit the wrong way. Settle onto the line for 60 seconds and hold altitude and airspeed. Calm air.

While it trains, open the viewer (`python src/viewer.py`) and pick the `s1_cruise` run. The curves update live and a
snapshot is saved every ~50k steps. **Compare the first snapshot with the last one.** That is the best way to understand RL.

When it finishes:
```bash
python src/evaluate.py runs/s1_cruise
```
This compares RL, the classic autopilot and a random pilot on the same 100 fresh seeds.

Then **add wind** and continue from the same network:
```bash
python src/train.py --name s1_wind --task cruise --wind 4 --gust 0.8 --init runs/s1_cruise --steps 300000
python src/evaluate.py runs/s1_wind
python src/evaluate.py runs/s1_cruise --wind 4 --gust 0.8     # trained without wind: what does it do in wind?
```
Note: with `--init`, `--steps` means "this many **more**".

**Ask yourself:** Does the throttle bar jitter in the viewer? Does the bank keep swinging left and right? (`w_smooth` penalizes that.)

---

## M2: Route following (stage 2)

```bash
python src/train.py --name s2_circuit --task circuit --init runs/s1_wind --wind 4 --gust 0.8 --steps 1000000
```
Task: the 4 airborne legs of the pattern (upwind climb, crosswind, downwind, base). Each episode starts on a random leg.
It switches to the next leg 30 m before the end of the current one.

While watching, check: **does it start turns early**, or does it overshoot the corner and turn after? The observation
includes "direction of the next turn"; learning to use it takes time. Does it lose altitude in turns?
(In a bank, part of the lift points sideways; it needs to raise the nose a bit.)

---

## M3: Autonomous landing (stage 3, the hardest)

First in **calm air**:
```bash
python src/train.py --name s3_land --task land --init runs/s2_circuit --wind 0 --gust 0 --steps 1000000
python src/evaluate.py runs/s3_land
```
Task: start on final approach (60 m, 6° glide slope) and land on the runway. A good landing = on the runway,
**sink rate under 1.5 m/s**, wings level (<10°), nose aligned with the runway (<20°).

Look at the side profile in the viewer: does the blue line follow the dashed line (the glide slope)? What does it do 5 m
above the ground? A good pilot raises the nose slightly and cuts the throttle (**flare**). The policy has to find this on
its own; nobody told it "flare", we only penalized hard touchdowns.

Check the `touchdown sink` column and the outcome counts in the `evaluate.py` output:
- lots of `overshot` = too high/fast on the glide, cannot reach the runway
- lots of `hard landing` = no flare
- `crash: touched down off the runway` = a lateral alignment problem

Then turn the wind on:
```bash
python src/train.py --name s3_land_wind --task land --init runs/s3_land --wind 4 --gust 0.8 --steps 1000000
```
In a crosswind the plane should approach **crabbed** (nose into the wind) but straighten the nose with the runway at touchdown.
This is hard for real pilots too. Do not be surprised if the success rate drops here; improving it is the real engineering of this project.

---

## M4: Takeoff (stage 4)

```bash
python src/train.py --name s4_takeoff --task takeoff --init runs/s3_land_wind --wind 4 --gust 0.8 --steps 500000
```
Task: it is parked at the start of the runway. Add throttle, stay on the centerline with the nose wheel, raise the nose at
enough speed, climb along upwind. Failing to lift off before the end of the runway, or leaving the runway, is a crash.

**Important experiment:** after it learns takeoff, test the same model on landing:
```bash
python src/evaluate.py runs/s4_takeoff --task land
```
If landing success dropped, that is **catastrophic forgetting**: the network forgot the old task while learning the new one.
It is a known problem with neural networks. The fix is M5.

---

## M5: Full mission, the final exam

```bash
python src/train.py --name s5_mission --task mission --init runs/s4_takeoff --wind 4 --gust 0.8 --steps 2000000
python src/evaluate.py runs/s5_mission            # full flight: always starts on the runway
```
In the `mission` task, 30% of episodes start parked on the runway and the rest start on a random leg of the route (final included).
That way the network sees all stages **mixed** at every step and forgets none of them. The end: a good landing.
But the viewer and `evaluate.py` start the mission **on the runway** by default: the exam is the full flight.
To start on a random leg like in training, use "mission start = random leg" in the viewer, and `--random-start` in evaluate.

In the viewer set task = mission, "mission start" = runway (default), and watch a few episodes with different seeds.
Takeoff → pattern → landing, one network.

Finally, compare honestly with the classic autopilot: `evaluate.py` gives you both side by side on the same seeds.
In which conditions is RL better, in which worse? Raise the wind to 6 (`--wind 6 --gust 1.2`): how do both break down?

**Watch the episodes that failed.** A 1-in-100 crash is almost impossible to find by trying random seeds in the viewer.
Add `--failures` and evaluate lists the seed and outcome of every failed RL / autopilot episode:
```bash
python src/evaluate.py runs/s5_mission --wind 6 --gust 1.2 --failures
#   RL: 2 failed
#     seed 10037  crash: touched down off the runway or too hard
#     seed 10071  hard landing  sink 1.42 m/s
```
In the viewer pick the same run, pilot and task, "mission start" = runway (or random leg if you used `--random-start`),
the same wind and gust, and type that seed. You see exactly that episode: same wind, same gusts, same actions.
(The seeds and outcomes above are only an example of the format.)

---

## M6: Reward engineering experiments (this is where the real learning is)

You can change the reward weights from a config. Copy `configs/ppo.yaml` and add under `env:`:
```yaml
env:
  task: land
  w_smooth: 0.0        # smooth-control penalty off
```
```bash
python src/train.py --name exp_nosmooth --config configs/my_exp.yaml --init runs/s2_circuit
```
Worth trying (change **one** thing at a time and write down the result):
1. `w_smooth: 0` → do the actions jitter? Could real servos handle that?
2. `w_progress: 0.2` (10x) → does it learn to "dive and speed up", ignoring airspeed/altitude errors? That is **reward hacking**.
3. `land_max_sink: 3.0` → with an easier landing, does it never learn to flare?
4. Train from scratch with `--task mission` and no `--init`. Does the curriculum really make a difference?
5. `gamma: 0.99` vs `0.995`: what changes in long episodes?

Write every run into a table (run name, what you changed, success/crash/sink, what you saw). Your runs are your lab notebook;
`train.py` will not let you overwrite a run with the same name.

### Teaching the flare (`w_flare`)

If `--failures` shows that the last few failures are **hard landings**, watch them in the viewer. Often the plane
follows the glide slope straight into the ground: nose down, throttle closed, no flare (often a gust just before touchdown).
More training in more wind does not fix that by itself: a hard landing is rare, and the reward only says "bad" at the
very end, so the network does not learn *which* of the last 30 decisions was wrong.

`w_flare` gives it that signal during the flare itself. Below `flare_height` (5 m) on final:
- the allowed sink rate shrinks with height: `flare_min_sink + flare_k * h` (1.5 m/s at 4 m, 1.0 at 2 m, 0.5 at touchdown),
- every m/s faster than that costs `w_flare` per step,
- the glide-slope altitude penalty is switched off there, because flaring means leaving the slope upwards.

It is **off by default** (`w_flare: 0`), so older runs and configs behave exactly as before. The observation is the same,
so you can fine-tune any earlier pilot. `configs/ppo_flare.yaml` has it on (mission, wind 6, gust 1.2):
```bash
python src/train.py --name targon_flare --config configs/ppo_flare.yaml --init runs/targon_w6 --steps 1000000
python src/evaluate.py runs/targon_flare --wind 6 --gust 1.2 --failures
python src/evaluate.py runs/targon_flare --wind 4 --gust 0.8
```
Compare with the run you started from on the **same** commands: success, `hard landing` count, and touchdown sink.
Note: the `reward` column is not comparable between runs with and without `w_flare` (the reward itself changed).
Then try `w_flare: 1.0` or `flare_height: 8` as a second experiment, one change at a time.

**Side effect to watch for: floating.** A pilot trained with `w_flare` can learn that the safest way to never sink
too fast is to never touch down: it flares, then floats half a metre above the runway all the way to the end
(`overshot: never touched down`). That is reward hacking: you rewarded "soft", and it found "never".
Two more options (also off by default) close that loophole:
- `w_float`: every step below `flare_height` past the aim point costs `w_float * (1 + metres past / 100)`,
- `bonus_early_touchdown`: a good landing at the aim point earns this much extra, fading to 0 at mid-runway.

`configs/ppo_flare_nofloat.yaml` has both on:
```bash
python src/train.py --name targon_land2 --config configs/ppo_flare_nofloat.yaml --init runs/targon_flare2 --steps 1000000
python src/evaluate.py runs/targon_land2 --wind 6 --gust 1.2 --failures
python src/evaluate.py runs/targon_land2 --wind 8 --gust 1.4 --failures
```
Look at the outcome counts: overshoots should drop **without** hard landings coming back.
Note: in strong wind some overshoots are physics, not the policy. With an 8 m/s tailwind the ground speed is ~23 m/s
and the runway past the aim point is only 250 m (~11 s); the classic autopilot overshoots too.

---

## Reading the curves

The 3 charts at the bottom of the viewer (average of the last 100 episodes):
- **episode reward** goes up but **success** does not: it is collecting reward some other way (a hack?). Watch it in the viewer.
- **crash** rises first and then falls: normal. First it gets bolder, then it learns from its mistakes.
- Nothing moves at all: did you forget `--init`? Or too few steps.

More detail: `tensorboard --logdir runs` (entropy, value loss, explained variance).

---

## Files

```
src/plane/aircraft.py   physics: lift/drag/stall, wind+gusts, ground phase, touchdown
src/plane/mission.py    runway, pattern waypoints, position relative to the line (guidance)
src/plane/env.py        Gymnasium env: tasks, observation, reward, termination   <- read this one the most
src/plane/autopilot.py  classic autopilot (the baseline)
src/train.py            PPO training (--task, --init, --wind, --gust, --steps)
src/evaluate.py         RL vs autopilot vs random, on the same seeds (--failures: seeds to replay)
src/viewer.py           browser viewer, http://localhost:8001
configs/ppo.yaml        PPO settings + env settings
configs/ppo_flare.yaml  same, plus the flare reward (w_flare), mission in wind 6
configs/ppo_flare_nofloat.yaml  flare + anti-float (w_float, bonus_early_touchdown)
tests/test_env.py       physics and task tests
```

## Troubleshooting

- `ModuleNotFoundError`: the venv is not active → `source ~/.venvs/rover/bin/activate`
- "no trained run yet" in the viewer: there is no model yet, pick `classic autopilot` as the pilot.
- Port busy: `python src/viewer.py --port 8002`
- Do not train on the GPU (MPS): the network is tiny, the CPU is faster. Same as in rover.
