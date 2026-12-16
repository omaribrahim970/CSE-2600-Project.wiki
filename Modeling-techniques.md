[text](url)# Modeling Techniques

We framed the problem as **binary classification**: for each 2nd or 3rd attempt, predict `made` (1 = good lift, 0 = missed) using only information known before the attempt. We tested two tree-based methods: a small decision tree that a coach can read, and a gradient boosting model (LightGBM) built for accuracy.

## Shared setup

Both methods use the same data, split, and scoring, so their results can be compared directly.

- **Data:** 3,374,137 attempts by 209,198 lifters (see [[Data]]).
- **Split by lifter:** train 150,624, validation 16,735, test 41,839 lifters. No lifter appears in more than one set, so each model is tested on people it has never seen and can't do well by memorizing individual lifters.
- **Validation set:** used to choose settings (tree depth, number of boosting rounds). The test set was used only once, for the final results.
- **Metrics:**
  - **ROC-AUC:** if you pick one made attempt and one missed attempt at random, the share of the time the model gives the made one a higher chance. 0.5 is a coin flip, and 1.0 is perfect.
  - **Log loss:** how accurate the predicted probabilities are. A model that says 90% on an attempt that gets missed is penalized much more than one that says 55%. Lower is better.
  - **Accuracy and share of misses caught:** using a 50% cutoff for "made."
- **Baseline:** predict each attempt's success as the average rate for its lift and attempt number, e.g. 48.6% for every 3rd-attempt bench and 87.7% for every 2nd-attempt deadlift. A useful model has to beat this, because it already captures the two biggest patterns in the data.

---

## Method 1: Simple decision tree

Goal: predict whether a powerlifter makes their 2nd or 3rd attempt, using a small decision tree that's easy to read.

Code - [simple_decision_tree.py](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/simple_decision_tree.py)

## What is a decision tree?

A decision tree is a flowchart of yes/no questions. Each attempt starts at the top, answers a question like "Is it a 3rd attempt?", and goes left for No or right for Yes. It keeps answering questions until it ends up in a final box.

Each final box shows the % of training attempts in that box that were made. If 50% or more were made, the tree predicts "made." If less than 50% were made, it predicts "missed."

## How it picks the questions

1. The tree starts with all the training attempts in one box (71% made).
2. It tries every possible question, like "3rd attempt?", "Bench?" or "Jump over 1%? 2%? 3%?".
3. It keeps the question that best separates makes from misses. 
4. Then it repeats inside each new box until it's 3 questions deep.

For example, the first question it picked was "3rd attempt?", because it split the attempts into 2nd attempts (83% made) and 3rd attempts (58% made), which separated makes from misses better than any other question.

## What the tree learned from

The tree learned from 150,624 lifters (about 2.4 million attempts) and was tested on 41,839 different lifters it had never seen. The data is split by lifter, so the tree can't just memorize a lifter.



The tree used 6 predictors:

1. attempt number (2nd or 3rd)
2. jump size in % (from the last attempt)
3. bench
4. deadlift
5. missed a lift earlier that day
6. equipped or raw

## Settings

```python
DecisionTreeClassifier(max_depth=3, min_samples_leaf=1000, random_state=0)
```

- max depth = 3 - What this means is the tree is 3 questions deep, so every attempt ends up in one of 8 boxes. 
- min samples leaf = 1000 - every box needs at least 1,000 attempts, so the tree can't make rules from a few lucky or unlucky lifts (overfitting).

## How to read the tree

Left = No, right = Yes. Blue predicts "made," orange predicts "missed."

Example: a raw lifter on their 2nd squat attempt who jumps 2%.
1. 3rd attempt? No, so go left (2nd attempts: 83% made).
2. Jump over 3.3%? No, so go left (small jump: 72% made).
3. Equipped? No, so go left to the Raw box: 75% made.

Since 75% is over 50%, the tree predicts this attempt will be made.

## Why we picked a decision tree

1. It's easy to explain. The whole model is just 7 yes/no questions, so anyone can follow it and see why an attempt is risky.
2. It finds cutoffs on its own, like "jump over 3.3%," without us having to guess them.
3. It finds combinations on its own, like equipment only mattering on small 2nd-attempt jumps.
4. It works with yes/no and number data together without any extra steps.

---

## Method 2: Gradient boosting (LightGBM)

**Code:** [`gbm_model.py`](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/lightgbm_model.txt) · **Trained model:** [`results/gbm/lightgbm_model.txt`](https://github.com/omaribrahim970/CSE-2600-Project/blob/main/results/gbm/lightgbm_model.txt)

### What it is

Gradient boosting builds many small decision trees one after another. The first tree makes a rough prediction. Each later tree is fit to the errors of the combined prediction so far, so attempts the model currently gets wrong have the most influence on the next tree. The final predicted chance of success is the combined output of all the trees. Our model stopped at about 960 trees.

LightGBM is a fast implementation of gradient boosting that handles millions of rows, categorical features like `lift` and `Federation`, and missing values without extra pre-processing.

### Why LightGBM instead of standard gradient boosting


1. **Speed on a large dataset.** To find the best split, standard gradient boosting sorts every value of every feature and checks every possible cutoff. LightGBM first groups each feature into a fixed number of bins (by default 255), so for `jump_pct` it checks at most 255 cutoffs instead of one per distinct value among millions of rows. Training with early stopping took [X minutes] with LightGBM. Standard gradient boosting runs on a single core and is far slower at this size, which would have made trying different settings impractical.

2. **Categorical features without one-hot encoding.** `Federation` has 106 categories. Standard gradient boosting needs one-hot encoding, which turns it into 106 separate yes/no columns and splits its information across them. LightGBM can split a categorical feature directly by grouping categories together (for example, putting the federations with stricter judging on one side).

3. **Built-in handling of missing values.** About 32% of rows have no earlier best lift, and `prev_jump_pct` is blank for every 2nd attempt. LightGBM learns at each split whether missing values should go left or right. With standard gradient boosting we would have to fill in those blanks ourselves, and any filled-in number, such as the average, would make a first-timer look like a lifter with an average history.

4. **Leaf-wise tree growth.** Standard gradient boosting grows each tree level by level. LightGBM grows the branch that reduces error the most, so it reaches the same accuracy with fewer splits. The risk is that leaf-wise trees can overfit, which we controlled with `num_leaves`, `min_data_in_leaf`, and early stopping on the validation lifters.

Other fast boosting libraries, such as XGBoost and scikit-learn's `HistGradientBoostingClassifier`, use similar ideas and would likely give similar results. We chose LightGBM for its native categorical support and speed. Comparing these libraries was not part of our research questions.

### Predictors

LightGBM used 25 features, all known before the attempt (definitions on the [[Data]] page):

- **This attempt:** `attempt`, `lift`, `weight_kg`, `jump_kg`, `jump_pct`, `rel_bw`
- **Earlier attempts on this lift:** `prev_weight_kg`, `prev_made`, `prev_jump_pct`, `opener_kg`, `opener_made`
- **Earlier in this meet:** `misses_earlier_lifts`, `bombed_earlier_lift`
- **Lifter history:** `n_prior_meets`, `days_since_last`, `prior_best_kg`, `pct_prior_best`, `prior_attempts`, `prior_make_rate`
- **Lifter and meet:** `Sex`, `Age`, `BodyweightKg`, `Equipment`, `Federation`, `year`

### Settings

- **Early stopping:** trees were added until log loss on the validation lifters stopped improving, which happened at about 960 trees. This keeps the model from fitting noise in the training data.
- **learning_rate = [value]:** how much each new tree can change the prediction. Smaller values need more trees but usually generalize better.
- **num_leaves = [value]:** the maximum number of end boxes in each small tree.
- [other settings from `lightgbm_model.txt`, if changed from defaults]

### Why it is a reasonable candidate

1. **The effect of a jump depends on the lift and attempt.** In our data, a 3rd attempt with a bigger jump is made 65% of the time on squat or deadlift but only 51% on bench. The 3-question tree can only make a few splits like this. LightGBM's 960 trees can learn a separate jump effect for each lift, attempt, and lifter situation.
2. **The relationship with jump size is not a straight line.** Success rises from a 0% jump to a peak around 3.5–6%, then falls (see [[Results]]). A linear model like logistic regression would need hand-built terms to capture a rise-then-fall shape. Trees capture it automatically.
3. **It can use many more features.** Lifter history (earlier bests, make rate at earlier meets) and meet context could matter, but adding them to a 3-question tree would crowd out the most important splits. Boosting can use all 25.
4. **Missing history is common.** About 32% of rows have no earlier best because the lifter has no earlier meet. LightGBM learns which way to send missing values at each split, so first-timers don't need made-up values.
5. **It predicts well-calibrated probabilities.** A coach cares whether a jump has a 70% or a 40% chance, not only which side of 50% it falls on.

Its main weakness is the reverse of the tree's: 960 trees can't be read by a person, so we explain it with feature importance and jump curves instead (see [[Results]]).

---

## How the two methods compare

| | Decision tree | LightGBM |
|---|---|---|
| Structure | 1 tree, 3 questions deep, 8 end boxes | About 960 small trees, built in sequence |
| Features | 6 | 25 |
| Interpretability | Can be read in full by a person | Explained through feature importance and plots |
| Main strength | Simple rules a coach can use | Accuracy and reliable probabilities |
| Main weakness | Few splits, so it misses many effects | A black box |

The two methods represent a real trade-off between interpretability and accuracy. To check that LightGBM's advantage isn't only from having more features, we also trained a deeper single tree on the same 25 inputs (see [[Results]]).