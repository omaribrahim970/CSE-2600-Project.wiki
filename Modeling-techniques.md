# Modeling Techniques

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

**Code:** [`simple_decision_tree.py`](link)

### What it is

A decision tree is a flowchart of yes/no questions about an attempt, such as "Is this a 3rd attempt?" or "Is the jump over 3.3%?" Each attempt follows the answers down to an end box, and the tree predicts "made" if 50% or more of the training attempts in that box were made.

To choose each question, the tree tries every possible feature and cutoff and keeps the one that best separates makes from misses, measured by **Gini impurity**: how mixed a box is between makes and misses. A box with 50% makes is as mixed as possible, and a box with 100% makes is pure. It then repeats inside each new box.

### Predictors

The tree used 6 features known before the attempt:

1. attempt number (2nd or 3rd)
2. jump size in %, from the last attempt and from the opener
3. whether the last attempt was made
4. whether the lifter missed a lift earlier that day
5. lift (squat, bench, deadlift)
6. equipped or raw

### Settings

- **max_depth = 3:** at most 3 questions per path, giving at most 8 end boxes. We tried deeper trees on the validation lifters. They scored only about 0.02 higher in AUC but had hundreds of boxes, which defeats the purpose of a readable model.
- **min_samples_leaf = 1,000:** every end box must contain at least 1,000 training attempts, so the tree can't create a rule from a small group of unusual attempts.

### Why it is a reasonable candidate

1. **It can be read and used by a coach.** Three questions and a percentage can be written on paper and checked at a meet. If a model is going to change how attempts are chosen, people need to understand and trust it.
2. **It finds cutoffs on its own.** We don't know in advance where a jump becomes "too big." The tree searches every cutoff and picks one from the data (for example, 3.3% for 3rd attempts).
3. **It handles different feature types without pre-processing.** Categories (lift, equipment), yes/no flags (made last attempt), and numbers (jump %) can all be used directly, with no scaling or dummy coding.
4. **It shows interactions explicitly.** A tree can ask a different second question depending on the answer to the first, such as asking about the jump only for 3rd attempts, which reflects that the same jump carries different risk in different situations.

Its main weakness is that a 3-question tree can only make a few such splits, so it can't capture many effects at once. That limitation is what motivates Method 2.

---

## Method 2: Gradient boosting (LightGBM)

**Code:** [`gbm_model.py`](link) · **Trained model:** [`results/gbm/lightgbm_model.txt`](link)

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