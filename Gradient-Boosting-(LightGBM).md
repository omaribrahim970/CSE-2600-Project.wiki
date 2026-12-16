# Gradient Boosting (LightGBM)

**Goal:** predict whether a powerlifter makes their 2nd or 3rd attempt more accurately than a single decision tree, and see how the size of the jump changes the chance of success.

**Code** - `[gbm_model.py]`

## Data

Same data as the decision tree: OpenIPF (OpenPowerlifting), 3,374,137 attempts by 209,198 lifters from 2010 onward. Target: `made`, 1 if the attempt was a good lift and 0 if it was missed.

## Predictors

LightGBM used the same 6 things known before the attempt as the tree, so the two models can be compared fairly:

1. attempt number (2nd or 3rd)
2. jump size in %, both from the last attempt and from the opener
3. made the last attempt
4. missed a lift earlier that day
5. lift (squat, bench, deadlift)
6. equipped or raw

[Add any extra features here, such as lifter history from earlier meets. If you used them, note that first-timers have no history (32% of rows) and are marked as missing instead of filled in with a guessed number.]

## Train / test split

Same split by lifter as the tree, so both models are tested on the same people:

Train - 150,624 lifters  Validation - 16,735 lifters  Test - 41,839 lifters

## How it works

Instead of one tree, LightGBM builds about 960 small trees one after another. Each new tree focuses on the attempts the earlier trees got wrong, and the final prediction combines all of them. This lets it learn effects that depend on other features, like a jump that is fine on deadlift but risky on bench, which a 3-question tree can't capture.

## Settings

- **Early stopping**: we kept adding trees until the score on the validation lifters stopped improving. It stopped at about 960 trees.
- **Learning rate** = [value]: how much each new tree is allowed to change the prediction.
- **num_leaves** = [value]: how complex each small tree can be.
- [any other settings you changed]

We scored the model with ROC-AUC and log loss. Log loss measures how good the predicted probabilities are, not only whether the made/missed call is right. Lower is better.

## Results (41,839 test lifters, 672,612 attempts)

| Model | ROC-AUC | Log loss | Accuracy | Misses caught |
|---|---|---|---|---|
| 3-question tree | 0.695 | 0.553 | 71.8% | 14% |
| Best single tree (same inputs) | 0.730 | – | – | – |
| **LightGBM** | **0.745** | **0.524** | **73.9%** | **33%** |

[Insert the model comparison chart]

LightGBM catches more than twice as many missed attempts as the simple tree. The tree predicts "made" almost every time because most attempts are made. LightGBM is better at spotting the risky ones.

## Effect of the jump

[Insert the plot of predicted success as only the jump changes]

We changed only the jump size and kept everything else the same, then looked at the predicted chance of success:

- A 2–5% jump is the sweet spot.
- Bigger jumps lower success, and bench is hit hardest: about 53% made at a 4% jump, but only 38% at 10%.
- Very small jumps are not safer either. The tree found the same thing: only 41% of tiny 3rd-attempt jumps are made. A lifter who only adds a little weight is often one who struggled on the last attempt.

This is a pattern the model learned, not cause and effect.

## Most important features

[Add the feature importance or SHAP plot, with 1–2 sentences on the top features]

## What we learned

1. LightGBM predicts best: AUC 0.745 on lifters it never saw, compared with 0.730 for the best single tree.
2. It catches 33% of misses compared with the simple tree's 14%, at slightly higher accuracy.
3. 3rd attempts, especially bench, are still hard to predict.
4. The trade-off: LightGBM is more accurate, but the simple tree is much easier for a coach to read and use.