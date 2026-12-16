# Go Heavy or Go Home

**CSE 2600 Final Project** · Omar Ibrahim · Sarv Machiraju · Divyansh Raghuvanshi

Can we predict whether a powerlifter makes their 2nd or 3rd attempt, and how much do the attempt number and the size of the jump matter?

## Why this problem

In a powerlifting meet, each lifter gets three attempts at squat, bench press, and deadlift, and their total is the best made attempt on each lift. Under IPF rules the bar can never get lighter, so every attempt is a risk-versus-reward choice. A small jump is a likely make. A big jump could win a medal or set a PR, but it might be a miss. Missing all three attempts on one lift means bombing out of the meet.

The risk is real: 2nd attempts are made 80–88% of the time, but 3rd attempts drop to 65% on squat, 60% on deadlift, and 49% on bench.

## Research questions

1. **Prediction:** Can we predict whether a lifter makes their 2nd or 3rd attempt from their profile and how the meet has gone so far?
2. **Effect of the attempt and jump:** How do the attempt number and the size of the jump relate to success?
3. **Model choice:** On lifters the model has never seen, which predicts better: a simple decision tree or a gradient boosting model?

## Data

OpenIPF, the IPF portion of the OpenPowerlifting database, a public-domain collection of powerlifting meet results (bulk CSV dated 2026-11-28). After cleaning: **3,374,137** 2nd and 3rd attempts by **209,198** lifters, from 2010 to 2026. The data is split by lifter, so every model is tested on people it has never seen.

## Key results

| Model | ROC-AUC | Accuracy | Misses caught |
|---|---|---|---|
| 3-question decision tree | 0.695 | 71.8% | 14% |
| LightGBM | **0.745** | **73.9%** | **33%** |

- **Prediction:** Partly possible. LightGBM reaches an AUC of 0.745 on new lifters, but 3rd attempts, especially bench, are still hard to call.
- **The jump:** A 2–5% jump is the sweet spot. Bigger jumps lower success, most on bench (about 53% made at a 4% jump, 38% at 10%).
- **Model choice:** LightGBM predicts best. The simple tree is easier to explain to a coach.

## Wiki pages

- [[Data and Cleaning]]: where the data comes from and how we cleaned it
- [[Single Decision tree]]: the simple, readable model
- [[Gradient Boosting (LightGBM)]]: the more accurate model
- [[Results and Takeaways]]: answers to the research questions and next steps
- [[Reproducing Our Work]]: how to run the code

## Repository layout

[List the main files and folders, e.g.]
- `simple_decision_tree.py`: decision tree model
- `[gbm_model.py]`: LightGBM model
- `[cleaning script / notebook]`: data cleaning
- `[slides / report]`