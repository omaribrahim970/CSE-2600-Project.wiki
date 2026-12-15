_**Single Decision tree**_

Goal: predict whether a powerlifter makes their 2nd or 3rd attempt, using a small decision tree that's easy to read.

Code - simple_decision_tree.py

_**Data**_:

Source: OpenIPF (OpenPowerlifting)
After cleaning: 3,374,137 attempts by 209,198 lifters, from 2010 onward
Target: made, 1 if the attempt was a good lift and 0 if it was missed. 70.6% of attempts are made.

_**Cleaning steps:**_

kept full-power meets from 2010 onward
removed duplicates, no-shows, doping disqualifications and typos
made one row per 2nd and 3rd attempt

_**Predictors**_:

The tree could use 6  things known before the attempt:

1) attempt number (2nd or 3rd)
2) jump size in %, both from the last attempt and from the opener
3) made the last attempt
4) missed a lift earlier that day
5) lift (squat, bench, deadlift)
6) equipped or raw

_**Train / test split**_:

The data is split by lifter, so the tree is tested on people it has never seen:

Train - 150624 lifters
Validation - 16735 lifters
Test - 41839 lifters 

_**How it works**_:

The tree is a flowchart of yes/no questions. To pick each question, it tries every option and keeps the one that best separates makes from misses. Each attempt ends up in one of 8 boxes. If 50% or more of a box's attempts were made, the tree predicts "made".

_**Settings**_:

max depth = 3 - What this means is it will be 3 questions deep. We tried deeper trees on the validation lifters. They only scored about 0.02 higher but had hundreds of boxes, so we kept 3 to make the tree easy to read.
min samples lead = 1000: every box needs at least 1,000 attempts, so the tree can't learn from mistakes/errors.

_**The tree**_

<img width="949" height="384" alt="Screenshot 2026-12-15 130614" src="https://github.com/user-attachments/assets/f4c1ca0b-e2c4-42ee-89f8-de44025a6096" />


Left = No, right = Yes. Blue predicts "made," orange predicts "missed."

Results (41,839 test lifters, 672,612 attempts)

<img width="599" height="341" alt="Screenshot 2026-12-15 131152" src="https://github.com/user-attachments/assets/86f55f27-9f59-4c0c-bc5c-0fe793692676" />

71.8%​ called right 


ROC-AUC: if you pick one made attempt and one missed attempt, it's how often the tree gives the made one the higher chance.

_**What we learned**_

1) Attempt number matters most: 2nd attempts are made 83% of the time, 3rd attempts 58%.

2) A tiny 3rd-attempt jump is risky: only 41% are made, and 34% if the lifter already missed a lift that day.

3) Raw vs. equipped: on small-jump 2nd attempts, raw lifters make 75% and equipped lifters 65%.

4) Safest and riskiest: deadlift 2nd attempts with a bigger jump are the safest at 89%, and 3rd-attempt bench is a coin flip at 51%.

_**What Model is better?:**_

LightGBM ranks attempts better (ROC-AUC 0.745), but the simple tree is much easier to explain.













