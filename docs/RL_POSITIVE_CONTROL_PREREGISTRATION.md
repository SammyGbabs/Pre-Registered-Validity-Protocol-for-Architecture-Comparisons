# RL Positive Control (Memory Demand) — Pre-Registration

**Status:** DRAFT. Not frozen. Change this line to `**Status:** FROZEN` in its own commit
before any claim-grade run. `Training/memory_control.py` refuses `--stage claim` until then.
After freezing, changes are dated amendments at the bottom, never in-place edits.

**Author:** Samuel Babalola. **Date registered:** _(fill at freeze)_
**Replaces:** the MiniGrid-Memory size ladder (S7 to S17Random) proposed in the project brief.

---

## 0. Why this exists, and why not the stock size ladder

The navigation study exercises the protocol where it returns **no**. This control asks whether
it returns **yes** on an RL task that contains the precondition, and **no** on a version of the
same task that does not. It is a check on the protocol, not a contribution about recurrence,
and it says nothing about inverted actor-critic asymmetry.

- **A** = recurrence (LSTM policy) versus a feedforward policy with a k-frame stack.
- **S** = the decision requires information that has left the feedforward policy's window.

The stock MiniGrid-Memory sizes do not vary S cleanly (checked on minigrid 3.4.0):

- In S7 and S9 a single frame can show the cue and both choices. A hand-written two-frame
  policy solves both in 1000/1000 episodes.
- S17Random draws a random corridor length per episode; about half its corridors are shorter
  than S13's, so the nominal top rung is not the hardest.
- Size changes corridor length, horizon and map together with memory demand.

## 1. Task and ladder (the only thing that varies is d)

`Environment/memory_gap.py`: one fixed 13x13 MiniGrid-Memory map. The agent starts at the left
end and the junction is 10 steps away. A two-way cue is shown in a dedicated observation
channel. The two arms hold a key and a ball in random order; the correct arm matches the cue.

**d = recall gap:** the cue switches off, permanently for the episode, once the agent is closer
than d steps to the junction. Map, horizon, dynamics, reward (1 correct, 0 wrong) and
observation size are identical at every rung.

**Rungs:** d in {0, 2, 4, 6, 8, 10}.

**Primary mode is `passive`:** the agent is carried along the corridor and acts once, at the
junction. This is deliberate. In a corridor the agent controls, it can store the cue in its own
behaviour (for example, pausing every step if the cue was a key), and a stacked policy can read
that back from its window. With no control before the junction that route is closed, which makes
the following exact rather than approximate:

> A policy with a k-frame window can solve rung d if and only if d <= k - 1. When d >= k, both
> cues give identical windows at the junction, so a deterministic policy scores exactly 0.5.

**Secondary mode is `active`:** same map and cue rule, but the agent steers (left, right,
forward). The boundary is then a prediction, not a guarantee.

## 2. Agents

| Agent | Window | Parameters |
|---|---|---|
| `mc_ff_k4` | 4 frames | matched to the LSTM within 10% |
| `mc_ff_k8` | 8 frames | matched to the LSTM within 10% |
| `mc_lstm`  | recurrent | reference |

PPO (SB3) and RecurrentPPO (sb3-contrib). All hyperparameters are in `configs/mc_*.yaml`. Budget,
learning rate, rollout size, discount and entropy bonus are the same for all three. The LSTM also
starts with forget-gate bias 1.0 (section 8).

**Runs:** 3 agents x 6 rungs x 10 seeds (0 to 9) = 180, passive mode.
Secondary: `mc_ff_k4` and `mc_lstm` x d in {0, 6} x 10 seeds = 40, active mode. Run only if a
one-seed active gate with the final configs (seed 140) gives `mc_ff_k4` 1.0 at d=0 and `mc_lstm`
1.0 at both rungs. Active results are reported whatever they show and do not affect the verdicts.
Package versions are those in `requirements.txt`.

## 3. Endpoint and statistics

Score per seed: success rate of the final deterministic policy over all 4 task contexts
(2 cues x 2 arm orders). This enumerates the task, so there is no evaluation sampling noise.
Aggregate: IQM and 95% stratified-bootstrap CI (rliable), 10 seeds.
**Primary endpoint:** gap(d) = IQM(LSTM) - IQM(feedforward), for each k.

Also report the number of seeds at success 1.0. IQM hides up to two failed seeds in ten.

## 4. Predictions

- **P1.** `mc_ff_k4` is >= 0.95 at d in {0, 2} and exactly 0.5 at d in {4, 6, 8, 10}.
- **P2.** `mc_ff_k8` is >= 0.95 at d in {0, 2, 4, 6} and exactly 0.5 at d in {8, 10}.
  **The break moves with k.** This is the main evidence that the ladder dials S and not difficulty.
- **P3 (attribution guard).** `mc_lstm` is >= 0.95 at every rung, and
  |IQM(d=10) - IQM(d=0)| < 0.05.
- **P4 (verdicts).** For k=4 the protocol reports "cannot test A" at d in {0, 2} and "can test A"
  at d >= 4. For k=8 the switch is between d=6 and d=8.

### Verdict rule (applied by `Analysis/rl_positive_control_analysis.py`, no discretion)

**Capability check, first.** S is present for both windows at d in {8, 10}. The LSTM must reach
IQM >= 0.95 at both. If it does not, the verdict everywhere is **implementation not capable**: a
missing difference would say nothing about the task.

Then, for each window k and rung d, in this order:

1. Feedforward IQM >= 0.95: **cannot test A**. The baseline already solves the rung.
2. Otherwise, if d <= k - 1, or the LSTM IQM is < 0.95, or P3 fails: **disqualified**. The rung is
   hard for a reason other than S.
3. Otherwise, if the LSTM's 95% CI lies entirely above the feedforward CI: **can test A**.
4. Otherwise: **unresolved**.

Using the LSTM both to show capability and to read the gap would be circular if the aim were to
learn whether recurrence helps. Here that answer is known, and the aim is to check the verdicts
against it. For an open hypothesis, capability has to be shown on a separate task.

The 0.5 values follow from the design. What the experiment can get wrong is whether the
feedforward agents learn every rung they are able to solve, and whether the LSTM learns every rung.

## 5. Interpretation table (fixed before claim-grade runs)

| Outcome | Meaning |
|---|---|
| P1, P2 and P3 hold | Control passes: the protocol says yes where S is present and no where it is absent, on one RL task. |
| LSTM also falls as d rises | Attribution fails. The rung is hard to learn, not only memory-dependent. Report; no positive verdict at those rungs. |
| Feedforward fails where d <= k-1 | Optimisation failure, not S. Those rungs are disqualified. Report. |
| Feedforward above 0.5 where d >= k | Impossible by design: the cue is leaking. Stop, fix, amend, re-run. |
| LSTM below 0.95 at d = 8 or 10 | Implementation not capable. No verdict about the task. The control fails. |
| Break does not move with k | The ladder is not dialling S. The control fails. |

## 6. Rules

- Pilots and gates use seeds >= 100, go to `results/csv/gate/`, and are never cited as results.
- Hyperparameters may change only before freezing, on the basis of pilots. Not after.
- No extra tasks, agents or rungs without a dated amendment.

## 7. Prior work to cite and distinguish

- Ni et al., NeurIPS 2023: definitions of memory length versus credit-assignment length, and
  Passive T-Maze, which the passive mode closely resembles.
- Cherepanov et al., arXiv 2412.06531: a procedure for valid memory evaluation, including
  MiniGrid-Memory.

The difference to claim: they validate tests of *memory*. This protocol is agnostic to the
hypothesis; memory is used here because the right answer is known.

## 8. Pilot disclosure

All pilots run before freezing (25 runs, 2026-12-30). They set the learning rate, its decay
and the step budget. They are calibration, not evidence. Raw rows:
`results/csv/gate/rl_memory_control_tuning_pilots.csv`.

| Setting | Agent | Mode | d | Seed | Final success | First solved at |
|---|---|---|---|---|---|---|
| A: lr 3e-4 constant, 200k | mc_ff_k4 | passive | 2 | 100 | 1.00 | 20000 |
| A: lr 3e-4 constant, 200k | mc_lstm | passive | 10 | 100 | 1.00 | 170000 |
| A: lr 3e-4 constant, 200k | mc_ff_k8 | passive | 6 | 100 | 0.75 | never |
| B: lr 1e-3 constant, 200k | mc_lstm | passive | 10 | 102 | 1.00 | 90000 |
| B: lr 1e-3 constant, 200k | mc_lstm | passive | 10 | 101 | 1.00 | 70000 |
| B: lr 1e-3 constant, 200k | mc_ff_k8 | passive | 6 | 101 | 1.00 | 10000 |
| B: lr 1e-3 constant, 200k | mc_ff_k8 | passive | 6 | 102 | 1.00 | 10000 |
| B: lr 1e-3 constant, 200k | mc_lstm | passive | 10 | 103 | 0.75 | never |
| B: lr 1e-3 constant, 200k | mc_ff_k8 | passive | 6 | 103 | 1.00 | 30000 |
| B: lr 1e-3 constant, 200k | mc_ff_k4 | passive | 2 | 101 | 0.75 | 10000 |
| C: lr 1e-3 linear decay, 300k | mc_lstm | passive | 10 | 103 | 1.00 | 70000 |
| C: lr 1e-3 linear decay, 300k | mc_lstm | passive | 10 | 104 | 1.00 | 170000 |
| C: lr 1e-3 linear decay, 300k | mc_ff_k4 | passive | 2 | 101 | 1.00 | 10000 |
| C: lr 1e-3 linear decay, 300k | mc_ff_k4 | passive | 2 | 102 | 1.00 | 10000 |
| C: lr 1e-3 linear decay, 300k | mc_lstm | passive | 10 | 105 | 1.00 | 210000 |
| C: lr 1e-3 linear decay, 300k | mc_ff_k8 | passive | 6 | 103 | 1.00 | 30000 |
| C: lr 1e-3 linear decay, 300k | mc_ff_k8 | passive | 6 | 104 | 1.00 | 10000 |
| C: lr 1e-3 linear decay, 300k | mc_lstm | passive | 0 | 101 | 1.00 | 20000 |
| C: lr 1e-3 linear decay, 300k | mc_lstm | passive | 6 | 101 | 1.00 | 20000 |
| C: lr 1e-3 linear decay, 300k | mc_lstm | passive | 10 | 106 | 1.00 | 240000 |
| D: lr 1e-3 linear decay, 400k (current configs) | mc_lstm | passive | 10 | 108 | 1.00 | 60000 |
| D: lr 1e-3 linear decay, 400k (current configs) | mc_lstm | passive | 10 | 107 | 1.00 | 30000 |
| D: lr 1e-3 linear decay, 400k (current configs) | mc_ff_k4 | passive | 4 | 107 | 0.50 | never |
| D-active: as D, active mode, 1M | mc_ff_k4 | active | 0 | 107 | 1.00 | 40000 |
| D-active: as D, active mode, 1M | mc_lstm | active | 6 | 107 | 1.00 | 50000 |

### Gate, seed 110, and the LSTM change it caused (2026-12-30)

Setting D, one seed, all 18 cells. Both feedforward agents matched P1 and P2 at every rung. The LSTM
solved every rung during training but finished at 0.75 at d = 2, 8 and 10 (1.00 at d = 0, 4, 6),
which would have failed P3.

Diagnosis, 19 LSTM runs (`results/csv/gate/rl_memory_control_lstm_diagnosis.csv`):

| Setting | d | Seed | Final | First solved at | Later evals below 1.0 |
|---|---|---|---|---|---|
| current settings (D) | 2 | 110 | 1.00 | 10000 | 3 |
| D, no advantage normalisation | 2 | 110 | 1.00 | 10000 | 0 |
| D, no advantage normalisation | 8 | 110 | 1.00 | 40000 | 1 |
| current settings (D) | 8 | 110 | 1.00 | 40000 | 9 |
| D, no advantage normalisation | 10 | 110 | 0.50 | never |  |
| D, 4 epochs | 10 | 110 | 0.50 | never |  |
| current settings (D) | 10 | 110 | 0.50 | never |  |
| D, target KL 0.02 | 10 | 110 | 0.50 | never |  |
| D, 4x rollout and batch | 10 | 110 | 1.00 | 150000 | 0 |
| D, 4 epochs | 10 | 111 | 0.50 | never |  |
| current settings (D) | 10 | 111 | 1.00 | 180000 | 1 |
| D, 4x rollout and batch | 10 | 111 | 0.50 | never |  |
| D, target KL 0.02 | 10 | 111 | 1.00 | 180000 | 0 |
| D, forget bias 1 and target KL 0.02 | 10 | 110 | 1.00 | 30000 | 2 |
| D, forget bias 1 (ADOPTED) | 10 | 110 | 1.00 | 60000 | 0 |
| D, forget bias 1 and target KL 0.02 | 10 | 111 | 1.00 | 20000 | 2 |
| D, forget bias 1 (ADOPTED) | 10 | 111 | 1.00 | 20000 | 0 |
| D, forget bias 1 and target KL 0.02 | 10 | 112 | 1.00 | 10000 | 2 |
| D, forget bias 1 (ADOPTED) | 10 | 112 | 1.00 | 10000 | 1 |

With PyTorch's default forget-gate bias (near 0) the LSTM found d = 10 late or never under every
update rule tried. **Adopted change:** forget-gate bias initialised to 1.0 (`lstm_forget_bias` in
`configs/mc_lstm.yaml`), standard practice for long gaps (Jozefowicz et al., 2015). It applies only
to the LSTM; the feedforward configs are unchanged, so their seed-110 gate still applies.

Re-gate with the adopted config, LSTM, seed 120: 1.00 at all six rungs, first solved by 30k steps
(`results/csv/gate/rl_memory_control_lstm_seed120.csv`).

Second re-gate, LSTM, seeds 130 and 131, run independently on the machine used for the claim-grade
runs (2026-12-31): 1.00 in all 12 cells, first solved by 40k steps
(`results/csv/gate/rl_memory_control_passive.csv`). No setting was changed afterwards.

This tunes the recurrent agent until it can learn the task. That is legitimate for a control whose
purpose is to contain a learnable S, but it must be stated in the paper.

---

## Amendments
