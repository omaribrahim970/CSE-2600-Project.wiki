# Single Decision Tree

All results are on the 41,839 test lifters (672,612 attempts).

## The tree

<img width="1211" height="693" alt="Screenshot 2026-12-10 233427" src="https://github.com/user-attachments/assets/28e5eee4-189a-4ad5-a0e9-7c0632a09191" />


Left = No, right = Yes. Blue predicts "made," orange predicts "missed." The % in each box is the share of training attempts that were made.

## Scores

1. Accuracy - 71.8% called right. 
2. ROC-AUC - 0.695. What this means is the tree does a good job ranking risky attempts below safe ones.
4. Makes caught - 95.9%
5. Misses caught - 14.0%
6. Validation ROC-AUC - also 0.695, so the tree didn't overfit.

## What the tree said vs. what really happened

<img width="665" height="372" alt="Screenshot 2026-12-15 232648" src="https://github.com/user-attachments/assets/4404619f-b58d-48a9-ab78-ad238879014b" />




## What mattered most

<img width="776" height="438" alt="Screenshot 2026-12-15 232803" src="https://github.com/user-attachments/assets/a6fec590-cb38-483d-9681-65fbb7ebaf95" />




## What we learned

1. Attempt number matters most: 2nd attempts are made 83% of the time, 3rd attempts 58%.
2. A tiny 3rd-attempt jump is risky: only 41% are made, and 34% if the lifter already missed a lift that day. These are the only boxes that predict "missed."
3. Raw vs. equipped: on small-jump 2nd attempts, raw lifters make 75% and equipped lifters 65%.
4. Safest and riskiest: deadlift 2nd attempts with a bigger jump are the safest at 89%, and 3rd-attempt bench is a coin flip at 51%.

## Compared to the other models

- Single decision tree - 0.695 ROC-AUC
- LightGBM - 0.745 ROC-AUC

LightGBM has a higher ROC-AUC, and it ranks attempts better than a single decision tree. However, the tree is much easier to interpret, since the whole model is just 7 yes/no questions.


## LightGBM

All results are on the 41,839 test lifters (672,612 attempts), who were never used in training or tuning.

**Exhibits:** [all metrics](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/metrics.json) · [metrics by lift and attempt](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/metrics_by_lift_attempt.csv) · [feature importance data](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/feature_importance.csv) · [jump curve data](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/jump_curve.csv) · [trained model](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/lightgbm_model.txt)

### How well it ranks attempts

![ROC curve for LightGBM and baseline on test lifters](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/roc.png?raw=true)

The ROC curve shows that at every possible cutoff, the share of made attempts the model correctly calls "made" (true positive rate) against the share of missed attempts it wrongly calls "made" (false positive rate). A curve closer to the top-left corner is better.

- **LightGBM: AUC 0.744.** Given one made and one missed attempt, it gives the made one the higher chance 74.4% of the time.
- **Baseline (lift × attempt): AUC 0.685.** The baseline can only give six different predictions, one per lift and attempt, which is why its curve has a few sharp corners.

The 0.059 gap shows that the other features such as jump size, earlier misses, and lifter history, add real information beyond knowing which lift and attempt it is. At a 50% cutoff, LightGBM gets 73.9% of attempts right and catches 33% of missed attempts, with a log loss of 0.524.

### Performance within each lift and attempt

| Lift | Attempt | Test attempts | Success rate | LightGBM AUC | Log loss, baseline | Log loss, LightGBM |
|---|---|---|---|---|---|---|
| Squat | 2 | 113,747 | 82.3% | 0.660 | 0.467 | 0.442 |
| Squat | 3 | 111,764 | 65.0% | 0.641 | 0.647 | 0.618 |
| Bench | 2 | 113,253 | 79.7% | 0.649 | 0.504 | 0.481 |
| Bench | 3 | 111,540 | 48.6% | 0.632 | 0.693 | 0.665 |
| Deadlift | 2 | 112,415 | 87.7% | 0.709 | 0.374 | 0.342 |
| Deadlift | 3 | 109,893 | 59.7% | 0.713 | 0.674 | 0.603 |

Within a single lift and attempt, the baseline gives every attempt the same prediction, so it cannot rank them (AUC 0.5). LightGBM reaches 0.63–0.71 in every group, so it can separate risky and safe attempts even among, for example, 3rd-attempt benches. It also lowers log loss in all six groups.

- **Deadlift is the most predictable.** Both deadlift groups have the highest AUC (0.709 and 0.713). On 3rd attempts, log loss drops by 0.071 (0.674 → 0.603), more than twice the improvement in any other group (0.023–0.032).
- **Bench 3rd attempts are the hardest.** They have the lowest AUC (0.632). With a 48.6% success rate, the baseline's log loss is 0.693, the value for a pure coin flip (ln 2 ≈ 0.693), and LightGBM only brings it down to 0.665.

### Can the probabilities be trusted?

![Calibration plot for LightGBM and baseline on test lifters](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/calibration.png?raw=true)

We grouped test attempts by their predicted chance of success and compared each group's average prediction with how often those attempts were actually made. Points on the dashed diagonal mean the predictions are accurate as probabilities.

LightGBM's points lie on the diagonal across its whole range, from about 32% to 95%. When it predicts 60%, about 60% of those attempts are made, so a coach could read its output directly as a chance of success. The baseline is also on the diagonal, but it only uses six values between 49% and 88%. LightGBM spreads attempts over a much wider range, which is what lets it flag a particular 3rd attempt as a 35% risk rather than just "a 3rd attempt."

### Which features the model relied on

![LightGBM feature importance by share of gain](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/feature_importance.png?raw=true)

The chart shows each feature's share of the total **gain**: how much the model's splits on that feature reduced log loss in training, summed over all 959 trees.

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

- **Attempt number dominates**, with a third of all gain. This matches the raw data, where 2nd attempts are made about 83% of the time and 3rd attempts about 58%.
- **`prev_jump_pct` partly stands in for attempt number.** It is blank for every 2nd attempt, so "is it missing?" is the same question as "is this a 2nd attempt?" Some of its gain overlaps with `attempt`. For 3rd attempts, it also captures that a big jump from attempt 1 to 2 suggests the lifter is already close to their limit.
- **`Federation` ranks 3rd.** We did not expect this, but this could be due to federations differing in competition level (national championships vs. local meets), referee strictness, or how results are recorded. We did not test which of these matters. It also means the model may not work as well for federations it hasn't seen.
- **Relative size matters more than raw kilograms.** `jump_pct` (7.5%) ranks far above `jump_kg` (2.1%), and `pct_prior_best` (4.6%) and `rel_bw` (4.9%) also rank high. A 10 kg jump is small for a 300 kg deadlifter but large for a 60 kg bencher.
- **`bombed_earlier_lift` ranks last (0.1%)**, probably because bombing out of an earlier lift is rare and mostly covered by `misses_earlier_lifts`.

Gain importance shows what the model used, not what causes success. It also has known biases: features with many possible cutoffs tend to get more credit, and closely related features (such as `jump_pct` and `jump_kg`) split credit between them.

### Effect of the jump

![LightGBM predicted success vs jump size by lift and attempt](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/jump_curve.png?raw=true)

To isolate the jump, we took test attempts where the previous attempt was made, set `jump_pct` to each value from 0% to 15% while keeping every other feature at its actual value, and averaged LightGBM's predicted chance of success.

| | Squat | Bench | Deadlift |
|---|---|---|---|
| **2nd attempt, peak** | 85.1% at 6.0% | 82.1% at 4.5% | 89.1% at 5.5% |
| 2nd attempt, 15% jump | 71.8% | 68.9% | 73.4% |
| **3rd attempt, peak** | 68.8% at 4.0% | 53.3% at 3.5% | 65.5% at 3.5% |
| 3rd attempt, 10% jump | 53.7% | 38.3% | 45.3% |
| 3rd attempt, 15% jump | 38.8% | 30.3% | 30.6% |

- **There is a sweet spot.** Predicted success peaks at a jump of about 3.5–4.5% on 3rd attempts and 4.5–6% on 2nd attempts. Beyond that, every extra percent lowers the chance.
- **Very small jumps are not safer.** A 0% jump on a 3rd-attempt squat is predicted at 56.8%, compared with 68.8% at 4%. Our hypothesis is that lifters who barely increase the weight are often ones whose previous attempt was a struggle, so a tiny jump is a sign the lifter is near their limit rather than a cause of the miss. The dip around 1% followed by a rise at 1.5% may reflect how few attempts fall in that range, since weights usually go up in 2.5 kg steps.
- **Bench has the lowest success at every jump size.** On 3rd attempts it barely changes between 1.5% and 4.5% (51–53%).
- **Deadlift falls fastest as the jump grows.** From a 4% to a 10% jump on 3rd attempts, deadlift drops 20.1 points (65.4% → 45.3%), compared with 15.1 for squat and 14.7 for bench.

These curves show a pattern the model learned, not cause and effect. Lifters choose their own jumps, so stronger or more confident lifters may pick different jumps for reasons the data doesn't capture.

### Summary

LightGBM outperforms the baseline on every lift and attempt, gives probabilities that can be read at face value, and shows a clear sweet spot for jump size. Its main limitation is 3rd-attempt bench, where even the best model is only modestly better than a coin flip.