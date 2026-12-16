## LightGBM results

All results are on the 41,839 test lifters (672,612 attempts), who were never used in training.

### Overall performance

| Model | ROC-AUC | Log loss | Accuracy | Misses caught |
|---|---|---|---|---|
| Baseline (lift × attempt) | 0.685 | – | – | – |
| 3-question decision tree | 0.695 | 0.553 | 71.8% | 14% |
| Best single tree (same inputs) | 0.730 | – | – | – |
| **LightGBM** | **0.744** | **0.524** | **73.9%** | **33%** |

<img width="750" height="750" alt="image" src="https://github.com/user-attachments/assets/cfecc5db-454b-4560-850c-bec41f2c1759" />

The ROC curve shows how many made attempts (true positive rate) the model correctly ranks above missed ones at every cutoff. The baseline curve has only a few corners because it can give just six different predictions, one per lift and attempt. LightGBM's curve sits above it everywhere.

The most informative comparison is against the baseline. The 3-question tree beats it by only 0.010 AUC (0.695 vs 0.685), so most of what the tree learns is just "which lift, which attempt." LightGBM adds 0.059 (0.744 vs 0.685), so the other features (jump size, earlier misses, lifter history) carry real information.

### Performance within each lift and attempt

| Lift | Attempt | Attempts | Success rate | LightGBM AUC | Log loss, baseline | Log loss, LightGBM |
|---|---|---|---|---|---|---|
| Squat | 2 | 113,747 | 82.3% | 0.660 | 0.467 | 0.442 |
| Squat | 3 | 111,764 | 65.0% | 0.641 | 0.647 | 0.618 |
| Bench | 2 | 113,253 | 79.7% | 0.649 | 0.504 | 0.481 |
| Bench | 3 | 111,540 | 48.6% | 0.632 | 0.693 | 0.665 |
| Deadlift | 2 | 112,415 | 87.7% | 0.709 | 0.374 | 0.342 |
| Deadlift | 3 | 109,893 | 59.7% | 0.713 | 0.674 | 0.603 |

Within one lift and attempt, the baseline gives every attempt the same prediction, so its AUC is 0.5. LightGBM reaches 0.63–0.71 in every group, which means it can tell risky and safe attempts apart even among, say, 3rd-attempt benches.

- **Deadlift 3rd attempts improve the most:** log loss falls by 0.071 (0.674 → 0.603), more than twice the improvement in any other group (0.023–0.032).
- **Bench 3rd attempts are the hardest:** the lowest AUC (0.632). With a 48.6% success rate the baseline's log loss is 0.693, essentially a coin flip (ln 2 ≈ 0.693), and LightGBM only brings it to 0.665.

### Calibration

![Calibration plot](figures/calibration.png)

We grouped test attempts by predicted chance of success and compared each group with its actual success rate. LightGBM's points lie on the diagonal from about 0.32 to 0.95: when it predicts 60%, about 60% of those attempts are made. So its probabilities can be read at face value. The baseline is also calibrated, but it only predicts six values between 0.49 and 0.88. LightGBM spreads attempts over a much wider range, which is what lets it flag a 3rd attempt as a 35% risk rather than just "a 3rd attempt."

### Feature importance

![Feature importance](figures/feature_importance.png)

This chart shows each feature's share of the total **gain**, meaning how much the model's splits on that feature reduced its error.

| Rank | Feature | Share of gain |
|---|---|---|
| 1 | `attempt` | 33.4% |
| 2 | `prev_jump_pct` | 9.5% |
| 3 | `Federation` | 7.6% |
| 4 | `jump_pct` | 7.5% |
| 5 | `lift` | 6.8% |
| 6 | `misses_earlier_lifts` | 5.4% |
| 7 | `rel_bw` | 4.9% |
| 8 | `pct_prior_best` | 4.6% |
| 9 | `prior_make_rate` | 4.1% |

- **Attempt number dominates**, matching the raw data: 2nd attempts are made about 83% of the time and 3rd attempts about 58%.
- **`prev_jump_pct` is partly a stand-in for attempt number.** It is blank for every 2nd attempt, so "is it missing?" is the same question as "is this a 2nd attempt?" Some of its gain duplicates `attempt`. The rest reflects that, for 3rd attempts, a big jump from attempt 1 to 2 suggests the lifter is already near their limit.
- **Federation ranks 3rd, which we did not expect.** Possible reasons include differences in competition level (national championships vs. local meets), referee strictness, or how results are recorded. We did not test these, and it means the model may not carry over to federations it hasn't seen.
- **Jump size matters both as a percentage and relative to strength:** `jump_pct` (7.5%) beats `jump_kg` (2.1%), and `pct_prior_best` (4.6%) and `rel_bw` (4.9%) also rank high. A 10 kg jump means something very different for a 100 kg lifter and a 300 kg lifter.
- **`bombed_earlier_lift` ranks last (0.1%)**, probably because it is rare and mostly covered by `misses_earlier_lifts`.

Gain importance has limits: features with many possible split points get more credit, and related features (such as `jump_pct` and `jump_kg`) share credit between them. It shows what the model relied on, not what causes success.

### Effect of the jump

![Predicted success vs jump size](figures/jump_curve.png)

We varied only the jump size from 0% to 15%, held the other features at their actual values, and averaged LightGBM's predictions. Both panels show attempts where the previous attempt was made.

| | Squat | Bench | Deadlift |
|---|---|---|---|
| **2nd attempt, peak** | 85.1% at 6.0% | 82.1% at 4.5% | 89.1% at 5.5% |
| 2nd attempt, 15% jump | 71.8% | 68.9% | 73.4% |
| **3rd attempt, peak** | 68.8% at 4.0% | 53.3% at 3.5% | 65.5% at 3.5% |
| 3rd attempt, 10% jump | 53.7% | 38.3% | 45.3% |
| 3rd attempt, 15% jump | 38.8% | 30.3% | 30.6% |

- **There is a sweet spot:** about 3.5–4.5% for 3rd attempts and 4.5–6% for 2nd attempts. Beyond that, every extra percent lowers the predicted chance.
- **Very small jumps are not safer.** A 0% 3rd-attempt jump on squat is predicted at 56.8%, compared with 68.8% at 4%. Our hypothesis is that lifters who barely increase the weight are often ones whose previous attempt was a struggle, so a tiny jump signals a lifter near their limit rather than causing the miss. The dip around 1% followed by the jump at 1.5% may come from few attempts in that range, since weights usually go up in 2.5 kg steps.
- **Bench is lowest at every jump size,** and on 3rd attempts it barely changes between 1.5% and 4.5% (51–53%).
- **Deadlift falls fastest as the jump grows:** from 4% to 10% on a 3rd attempt, deadlift drops 20.1 points (65.4% → 45.3%), compared with 15.1 for squat and 14.7 for bench.

This is a pattern the model learned from past meets, not cause and effect: lifters choose their own jumps, so stronger or more confident lifters may pick different jumps for reasons the data doesn't capture.

### Why LightGBM is preferred

LightGBM is the better predictor on every measure: higher AUC (0.744 vs 0.730 for the best single tree with the same inputs), lower log loss (0.524 vs 0.553), and it catches more than twice as many misses (33% vs 14%). Its probabilities are also well calibrated, so a coach could use them directly.

The 3-question tree is still useful because it can be read in seconds and written on a piece of paper, while LightGBM's 960 trees cannot. If the goal is a rule of thumb for coaches, the tree wins. If the goal is the most accurate risk estimate, LightGBM does.