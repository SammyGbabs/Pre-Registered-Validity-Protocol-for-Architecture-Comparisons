# Capacity Probe (Study 2, Navigation) - Pre-Registration

**Status:** DRAFT
(To freeze: change the line above to FROZEN, fill the date, commit on its own, push. Claim-grade
runs are blocked until then. Afterwards, changes are dated amendments at the bottom only.)

**Author:** Samuel Babalola. **Date registered:** _(fill at freeze)_

---

## 0. Why

The inverted-asymmetry hypothesis needs a task where the policy is hard to represent while the
value function is easy (S). The navigation study argued that S is absent but never measured it, and
workshop reviewers asked what "hard" means. This probe measures it: **how small a network can copy
what the trained agent learned?**

This experiment was designed after the navigation results were known. It tests the explanation
given for them. It is not an independent replication.

## 1. Procedure

Cells: the five where the symmetric baseline succeeds (`ppo_exp1`, `p2_strict_sym`, `p2_alias_sym`,
`p2_proxnoise_sym`, `p2_flicker07_sym`). Flicker p = 0.8 is excluded: there is no competent policy
to copy. Seeds 0 to 9, so 50 agents.

For each cell and seed:

1. Train the symmetric agent with its existing config. Original checkpoints were not kept, so these
   are new runs with the same configs and seeds.
2. Collect 300 episodes (100 more held out) with 10% random actions, labelled with the agent's own
   action and value.
3. Fit copies with one hidden layer of width 0 (linear), 1, 2, 4, ..., 256, three restarts each:
   - **policy**, with two DAgger rounds. The copy is chosen by held-out agreement, never by success.
   - **value**, standardised.
   - **shuffled**: one random action per distinct observation. Same inputs, no structure.
4. Score on 200 fresh episodes (policy success) or held-out states (value).

Settings: `configs/capacity_probe.yaml`.

## 2. Measure

**Smallest sufficient width**: the smallest width such that it and every larger width pass.

- policy: success >= 95% of the agent's own success
- value: held-out R^2 >= 0.95
- shuffled: agreement >= 95% on the states it was fitted to

## 3. Predictions

- **C1.** The policy is easy in every cell (rule below).
- **C2.** In the three cells with deterministic observations, the policy needs no more width than
  the value function in at least 9 of 10 seeds. That is the opposite of "policy-hard, value-easy".
- **C3.** Calibration: the shuffled target needs more than 16 units for every agent.

## 4. Verdict per cell (applied by `Analysis/capacity_probe_analysis.py`)

1. C3 fails in the cell: **probe not calibrated**, no verdict.
2. Policy width <= 16 in at least 9 of 10 seeds: **policy easy, S absent**.
3. Policy width > 256 in at least 9 of 10 seeds: **policy hard, S present**.
4. Otherwise: **intermediate**.

If a cell comes out hard or intermediate, the paper's explanation for that cell is wrong or
incomplete and will be reported as such.

## 5. Limits, stated in advance

- It measures what is needed to **represent** the learned policy, not to **learn** it with RL. Extra
  depth could still help optimisation. The hypothesis as stated is about representation.
- It measures the policy these agents learned, not every good policy.
- C2 compares widths under two different criteria (success and R^2), so it is an ordering under
  these definitions, not an exact ratio.
- The shuffled target shows the probe can return "hard". It is not a realistic hard policy.

## 6. Related work

- Rusu et al., Policy Distillation (arXiv 1511.06295): trained policies can be compressed heavily.
- Feng and Zhong (arXiv 2312.17248): in their theoretical constructions the optimal value function
  is harder to represent than the optimal policy, the reverse of the ordering this hypothesis needs.

## 7. Pilot disclosure

Smallest sufficient width, seeds 100 and 101 (`results/csv/gate/capacity_probe_pilots.csv`):

| Cell | Seed | Agent success | Policy | Value | Shuffled |
|---|---|---|---|---|---|
| `p2_alias_sym` | 100 | 1.000 | 0 | 2 | never |
| `p2_flicker07_sym` | 100 | 0.990 | 0 | 4 | never |
| `p2_flicker07_sym` | 101 | 0.995 | 0 | 4 | never |
| `p2_proxnoise_sym` | 100 | 0.900 | 1 | 0 | never |
| `p2_proxnoise_sym` | 101 | 1.000 | 1 | 1 | never |
| `p2_strict_sym` | 100 | 1.000 | 0 | 2 | never |
| `ppo_exp1` | 100 | 1.000 | 0 | 2 | never |
| `ppo_exp1` | 101 | 1.000 | 0 | 1 | never |

An earlier pilot (seed 100) scored success on 15 episodes and chose the copy on those same episodes.
Both were changed because the noisy cell was unstable. C2 was restricted to deterministic cells
because the value function is also near-linear in the noisy-sensor cell. Thresholds did not change.

---

## Amendments
