## 5. Conclusions

**F4 is not supported as a consistent effect.** The reading rule asked for a
lower macro-F1 in the smallest quartile (or padded stratum) for every
ResNet-18 model and seed, both pooled and within each validation event.

| Check (ResNet-18 models × seeds) | Runs where the small / padded stratum is worse | Mean gap (large − small, or unpadded − padded) |
|---|---|---|
| Size, pooled | 12 / 12 | +0.078 |
| Size, within hurricane-matthew | 0 / 12 | −0.080 |
| Size, within socal-fire | 12 / 12 | +0.115 |
| Padding, pooled | 12 / 12 | +0.026 |
| Padding, within hurricane-matthew | 12 / 12 | +0.054 |
| Padding, within socal-fire | 8 / 12 | +0.005 |

- **Building size.** Pooled over both events, the smallest buildings score
  lower. However, the gap reverses inside hurricane-matthew, where small
  buildings score *higher* than large ones. The pooled gap is largely event mix
  and class mix. The smallest quartile is 75% hurricane-matthew and only 31%
  no-damage, while the largest is 78% socal-fire and 76% no-damage. Small
  buildings are therefore not harder in general; the size effect depends on
  the disaster.
- **Padding.** Padded crops score lower in every hurricane-matthew run, by
  0.054 on average, but in socal-fire the gap is small (0.005) and appears in
  only 8 of 12 runs. Padding may hurt on some events, but the evidence is not
  consistent enough to call it a general failure mode.
- **Minimum crop.** Buildings at the 32-pixel minimum crop side score lower
  for every ResNet-18 model (0.03–0.07 macro-F1), with the same event-mix
  confound as the size quartiles.

**Implication.** Crop size and padding do not explain the low test scores on
hurricane-harvey. Changing the crop rule (for example a larger minimum crop
or mirror padding) is not justified by this evidence. Any such change would
also have to be judged on the LOEO folds (E12), not on the frozen test
events.

**Limitation.** The checkpoints were selected on these validation events, and
only two events are available, so the within-event checks rest on one
hurricane and one wildfire.
