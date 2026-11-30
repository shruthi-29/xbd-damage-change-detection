## 6. Conclusions

**H1 beyond the test event: mixed (by the reading rule fixed in advance).**
Over the 8 held-out development events, the team model's equal-event mean
macro-F1 is 0.317, against 0.306 for post-only. The mean Δ is +0.011, with a
95% CI over folds of −0.004 to +0.025, so the CI includes zero.

| Held-out event | Post-only | Team model | Δ macro-F1 [95% scene-bootstrap CI] | Δ severity MAE |
|---|---|---|---|---|
| hurricane-florence (flood) | 0.240 | 0.230 | −0.010 [−0.030, +0.009] | +0.160 |
| hurricane-matthew | 0.320 | 0.321 | +0.002 [−0.018, +0.022] | −0.039 |
| hurricane-michael | 0.364 | 0.412 | **+0.049 [+0.035, +0.062]** | −0.028 |
| mexico-earthquake | 0.154 | 0.162 | **+0.008 [+0.001, +0.016]** | −0.383 |
| midwest-flooding (flood) | 0.320 | 0.319 | −0.001 [−0.027, +0.029] | +0.034 |
| palu-tsunami | 0.309 | 0.318 | +0.009 [−0.015, +0.052] | −0.089 |
| santa-rosa-wildfire | 0.427 | 0.434 | +0.008 [−0.002, +0.017] | −0.090 |
| socal-fire | 0.319 | 0.339 | **+0.021 [+0.007, +0.034]** | −0.175 |

- **Consistency.** The team model is better in 6 of 8 folds. Its CI excludes
  zero in 3 folds (michael, mexico-earthquake, socal-fire) and is below zero in
  none. The sign test gives p = 0.29.
  - Pooled over all held-out buildings, macro-F1 rises from 0.343 to 0.371
    and severity MAE falls from 0.757 to 0.626.
  - Severity MAE is lower for the team model in 6 of 8 folds, 5 of them with a
    CI below zero.
- **Sensitivity.** Restricting macro-F1 to classes with at least 50 buildings
  changes only mexico-earthquake and palu-tsunami. Every fold keeps the same
  sign, and the mean Δ is +0.012.
- **Compared with the main run.** On the frozen test events, the team model
  also beat post-only by a small margin (0.230 vs 0.221). LOEO shows the same
  direction on most unseen development events, but the effect is small and not
  established at 95% across events.

**F3: the team model's advantage disappears on floods, but the major-damage
collapse is not flood-specific.**
- The two flood folds are the only folds where the team model is worse, on
  both macro-F1 and severity MAE (florence +0.160, midwest-flooding +0.034;
  both CIs above zero).
- hurricane-florence reproduces the Harvey pattern: major-damage recall is
  0.08 for post-only and 0.04 for the team model.
- However, midwest-flooding does not: major-damage recall there is about 0.70.
- Major-damage recall is also low on non-flood hurricanes: matthew 0.07–0.11
  and michael 0.17–0.20.
- The data therefore point to two separate problems. Change features do not
  help on flood damage. Separately, major damage is poorly recognised on
  hurricanes in general, not only on Harvey.

**F2: not supported.** Across the 8 folds, major-damage recall shows no
reliable relation to the class-mix gap between the held-out event and
training. For the major-damage share gap, Spearman ρ = −0.43 for post-only
(p = 0.29) and −0.14 for the team model (p = 0.74). The two events with the
largest excess of major damage over the training mix (florence +0.17,
matthew +0.11) do have low major-damage recall, which fits F2, but eight
folds cannot separate this from event type.

**Limitations.**
- One seed per fold, so per-fold differences include training noise (main-run
  SD across seeds is about 0.005).
- The checkpoint was selected on in-event inner validation, which is less
  conservative than the main run's event-held-out validation. It applies to
  both models equally.
- Only the post-only and team models were run, so LOEO says nothing about
  [pre, post] concatenation, which matched or beat the team model on the test
  events.
- Per-event class counts are very uneven; see the per-class table for classes
  with fewer than 50 buildings.
