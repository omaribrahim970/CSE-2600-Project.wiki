# Results - Single Decision Tree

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

and LightGBM ranks attempts better. But the tree is much easier to explain, since the whole model is just 7 yes/no questions.