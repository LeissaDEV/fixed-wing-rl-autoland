# Fixed-wing RL autoland: takeoff, traffic pattern and landing in gusty wind

The idea for this model (I call it Targon) came from the SİHA (armed UAV) team at my school. It is a simulation,
not an autopilot you could put on a real plane, but it is one of the first models I ever trained, so it means a lot to me.

A small fixed-wing plane learns with PPO, in a simplified simulator, to take off from the runway, fly a fixed traffic
pattern in wind and land back on the same runway. Further down is the lab notebook of every run I trained, in order.

![A full flight in the viewer: takeoff, traffic pattern, landing (2x speed)](docs/flight.gif)

## Result

Best model: `targon_land2`. Success = a soft landing on the runway after a full flight.

| Max wind (m/s) / gust | RL (`targon_land2`) | Classic autopilot |
|---|---|---|
| 4 / 0.8 (earlier training stages) | **100%** | 85% |
| 6 / 1.2 (trained here) | **100%** | 51% |
| 8 / 1.4 (never seen in training) | **98%** | 30% |

This is a **simplified simulator** (not a full 6-DOF flight model), and the baseline is a **simple hand-tuned P-controller
autopilot**, not ArduPilot or a well-tuned PID. Wind 4 and 8 rows are over 500 episodes, the wind 6 row over 100.
The autopilot's wind 4 number is from 100 episodes.

## Try the best model

The trained `targon_land2` model is in this repo (`runs/targon_land2/`), so you can watch it without training anything.
After the one-time setup at the bottom of this page:
```bash
python src/viewer.py                                              # pick run = targon_land2, pilot = RL, task = mission
python src/evaluate.py runs/targon_land2 --wind 8 --gust 1.4      # RL vs autopilot vs random, 100 seeds
```

> The terminal commands are at the bottom of this page.

---

## Abbreviations

**w** = wind (m/s), **g** = gust, **sink** = descent rate at touchdown (m/s, lower is better),
**AP** = classic autopilot. Unless stated otherwise, every test was run over 100 episodes.

## Family tree

This is roughly how the planes' family tree ended up after training:

```
s1_cruise -> s1_wind -> s2_circuit -> s3_land -> s3_land_wind -> s4_takeoff -> s5_mission
                                        |                           |
                                        +-> targon_deneme_1         +-> targon_yeni -> targon_yeni_2
                                            (w_cross 0.2)                    |
                                                                             +-> targon_w6 -> targon_flare2 -> targon_land2  <- BEST MODEL
```

---

## Runs

### 1. `s1_cruise`: stable flight
- **Settings:** task cruise, w0 g0, 300k steps, from scratch.
- **Goal:** To see whether it can follow the lines and whether it understands the reward system.
- **Result:** M1 done. The numeric evaluate result was not saved.
- **What we learned:** Because `w_smooth` penalizes moving the controls harshly, it followed the lines nicely.

### 2. `s1_wind`: stable flight in wind
- **Settings:** task cruise, w4 g0.8, init s1_cruise, 300k.
- **Goal:** I trained this model to see whether it could learn to keep its balance in wind.
- **Result:** When I watched it, it struggled to adapt to the wind (not measured with evaluate).
- **What we learned:** We could have trained it more.

### 3. `s2_circuit`: route following
- **Settings:** task circuit, w4 g0.8, init s1_wind, 1M.
- **Result:** RL 100% success, 0% crash. AP also 100%. RL's reward is about 3 points higher.
- **What we learned:** The task is too easy for the autopilot, so the two are tied. A higher reward does not mean a better pilot.

### 4. `s3_land`: landing (calm air)
- **Settings:** task land, w0 g0, init s2_circuit, 1M.
- **Result:** RL 100%, sink **0.26**. AP 100%, sink 0.90. RL landed 3.5 times softer.
- **What we learned:** Landing was the first place where RL beat the classic method.
- **Side problem:** The plane did not follow the line "aesthetically". Because the line-deviation penalty (`w_cross`) was only 0.05, it was kind of cheating.

### 5. `targon_deneme_1`: sticking tightly to the line (`configs/tight_line.yaml`)
- **Settings:** task land, w0 g0, **w_cross 0.2** (4x), init s3_land, 1M.
- **Result:** Success dropped from 100% to **66%**. 34% of the episodes were "overshot: never touched down".
- **Observation:** It looked bad when watched in mission. That was because it was trained on land and watched on mission (task mismatch). Watched on land, it followed the line more neatly.
- **What we learned:** The agent locked onto the line and neglected descending. It looked "nice" to the eye but the numbers were bad, which is why we always ran evaluate. **This experiment did not recover.** We continued the chain from s3_land. Line following improved later with mission training (see targon_yeni_2).

### 6. `s3_land_wind`: landing in wind
- **Settings:** task land, w4 g0.8, init s3_land, 1M.
- **Result:** At w4, RL **99%**, sink 0.24; AP 79%, sink 1.08. At w6 (never seen), RL **94%**, sink 0.28; AP 42%, sink 1.32.
- **What we learned:** Generalization. In wind it had never seen, the autopilot couldn't do anything. TARGON DID IT!!

### 7. `s4_takeoff`: takeoff
- **Settings:** task takeoff, w4 g0.8, init s3_land_wind, 500k.
- **Result:** Takeoff 100%. But tested with `--task land`, landing **collapsed from 99% to 33%** (65% overshoot).
- **What we learned:** **Catastrophic forgetting.** While learning the new task it forgot the old one, because the same weights were learning two opposite tasks.

### 8. `s5_mission`: full mission (the fix for forgetting)
- **Settings:** task mission, w4 g0.8, init s4_takeoff, 2M.
- **Result:** Landing came back from 33% to **98%**. Mission score: 78.
- **What we learned:** Showing the tasks mixed in the same training solves the problem of not knowing what to do in which situation. 70% of mission training episodes start at a random point on the route.

### 9. `targon_yeni`: full mission, with a clean name
- **Settings:** task mission, w4 g0.8, init s4_takeoff, 2M (the same as s5_mission, with a new name).
- **Result:** Mission at w4: RL **100%**, sink 0.73; AP 85%, sink 1.04. Land at w4: RL 98%, sink 0.83; AP 79%. Mission at w6: RL **98%** (1 crash, 1 hard landing), sink 0.74; AP 51%.
- **Problem:** The reward was low (RL 72.9, AP 94.9). On the turn from base to final it turned the corner late and drew an S.
- **What we learned:** Success rate and sink matter more than reward. The low reward showed that the plane was flying "ugly".

### 10. `targon_yeni_2`: continued training
- **Settings:** task mission, w4 g0.8, init targon_yeni, 2M.
- **Result:** 98%, reward 75.4. The S on final almost disappeared.
- **What we learned:** It learns to "finish" first and to "finish nicely" later. The line-following problem got better here.

### 11. `targon_w6`: training in stronger wind
- **Settings:** task mission, **w6 g1.2**, init targon_yeni, 1M.
- **Goal:** Fix targon_yeni's 2 failures at w6.
- **Result:** Still 98% at w6; the remaining failures are hard landings. At w8: 94% (100 ep), 95% over 500 ep (15 hard landings, 5 overshoots).
- **Diagnosis:** I found the seed with `--failures` and watched it in the viewer. The plane follows the glide slope perfectly but keeps the same angle all the way into the ground: **no flare**.
- **What we learned:** Training with more wind did not fix it. The problem was not training time, it was the reward.

### 12. `targon_flare`: unfinished
- **Settings:** `configs/ppo_flare.yaml` (w_flare 0.5), init targon_w6.
- **Result:** No model. The training did not finish on the first try and was re-run as `targon_flare2`.

### 13. `targon_flare2`: flare reward
- **Settings:** `configs/ppo_flare.yaml`: mission, w6 g1.2, **w_flare 0.5**, init targon_w6, 1M.
- **What was added:** In the last 5 metres, the allowed descent rate shrinks with height. Descending faster than that is penalized every step.
- **Result (w8 g1.4):** RL **73%**, 0 hard landings, sink 0.30, but **25 overshoots**. AP 36%. Result at w6: ?
- **Diagnosis (seed 10003):** The plane floated 1 m above the runway along its whole length and never touched down.
- **What we learned:** **Reward hacking.** We said "land softly", and the network found "never land". We didn't solve the problem, we only moved it somewhere else.

### 14. `targon_land2`: flare + anti-float penalty (BEST)
- **Settings:** `configs/ppo_flare_nofloat.yaml`: mission, w6 g1.2, w_flare 0.5, **w_float 0.05**, **bonus_early_touchdown 20**, init targon_flare2, 1M.
- **What was added:** Staying in the air low down after passing the aim point is penalized. A good landing near the aim point earns a +20 bonus.
- **Result:** w4 100% (500 ep), w6 100%, w8 98% (500 ep: 4 hard landings, 4 overshoots, sink 0.45; AP 30%).
- **What we learned:** We found the reward hack and closed it. Compared to targon_w6, the net gain is mostly in hard landings: from 15 to 4. We measured the difference over 500 episodes instead of 100, because a 4-point difference over 100 episodes could be noise.

---

## Terminal commands

### One-time setup
```bash
git clone https://github.com/LeissaDEV/fixed-wing-rl-autoland.git
cd fixed-wing-rl-autoland
python3 -m venv .venv                         # create the Python environment
source .venv/bin/activate
pip install -r requirements.txt               # install the libraries (stable-baselines3, gymnasium, torch...)
```

### First thing in every new terminal tab
```bash
cd fixed-wing-rl-autoland                     # go to the project folder (wherever you cloned it)
source .venv/bin/activate                     # activate the Python environment; you should see (.venv) at the start of the line
```
If you skip this you get "python not found".

### Rule: one tab = one program
Commands typed into the tab where the viewer is running do not run; they are only printed. Open a new tab with **Cmd+T**.

### Tests
```bash
pytest -q        # checks that the simulator is sound (everything should say "passed")
```

### Viewer (live watching)
```bash
python src/viewer.py                # opens http://localhost:8001: pick a run, pilot, task, wind and seed and watch
python src/viewer.py --port 8002    # opens it on another port if 8001 is taken
kill $(lsof -ti :8001)              # on "Address already in use": stops the old viewer still holding port 8001
```
When env.py changes, stop the viewer with **Ctrl+C** and start it again. Otherwise it keeps running the old code ("unknown env options" error).

### Training (`train.py`)
```bash
python src/train.py --name s1_cruise --task cruise --steps 300000
#   --name    name of the run, saved to runs/<name>/ (you cannot overwrite a run with the same name)
#   --task    cruise | circuit | land | takeoff | mission
#   --steps   how many steps to train (with --init: "this many MORE")

python src/train.py --name s1_wind --task cruise --wind 4 --gust 0.8 --init runs/s1_cruise --steps 300000
#   --wind / --gust   wind and gust during training
#   --init            continue from this run's model instead of from scratch (curriculum)

python src/train.py --name targon_land2 --config configs/ppo_flare_nofloat.yaml --init runs/targon_flare2 --steps 1000000
#   --config  settings file (reward weights included). Default: configs/ppo.yaml
```
Ready-made config files:
- `configs/ppo.yaml`: default settings
- `configs/tight_line.yaml`: w_cross 0.2 (targon_deneme_1), only on my Mac, not in this repo
- `configs/ppo_flare.yaml`: flare reward (targon_flare2)
- `configs/ppo_flare_nofloat.yaml`: flare + anti-float penalty (targon_land2)

If a run says "already exists", pick a new `--name` or delete the unfinished folder: `rm -rf runs/<name>`

### Evaluation (`evaluate.py`)
```bash
python src/evaluate.py runs/targon_land2
#   measures RL, the autopilot and a random pilot side by side on the same 100 seeds (with the run's own task/wind)

python src/evaluate.py runs/targon_land2 --wind 8 --gust 1.4     # test in different (unseen) wind
python src/evaluate.py runs/s4_takeoff --task land               # test on another task (to measure forgetting)
python src/evaluate.py runs/targon_land2 --episodes 500          # more episodes, less noise
python src/evaluate.py runs/targon_land2 --failures              # lists the seeds of the failed episodes
python src/evaluate.py runs/targon_yeni --random-start           # starts the mission on a random leg, like in training
```
Output columns: **success** (the main metric), **crash**, **reward** (don't compare it between runs whose reward
is defined differently), **touchdown sink** (lower = softer landing) and the failure types (hard landing, overshot, lost...).

### Watching a failed episode
1. Get the list of seeds with `python src/evaluate.py runs/<run> --wind 6 --gust 1.2 --failures` (the ones under the RL heading).
2. In the viewer, pick the same run, pilot RL, the same task, the same wind and gust, mission start = runway, then type that seed.
3. Exactly the same episode plays. Look at the top and side views to find where it goes wrong.
