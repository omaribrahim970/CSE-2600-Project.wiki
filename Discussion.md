# Discussion - Single Decision Tree vs LightGBM

## What went well

1. The tree is easy to explain. The whole model is only 7 yes/no questions, so anyone can follow it from top to bottom and see why an attempt is risky.
2. It found the important patterns on its own. Without us telling it, it found that attempt number matters most, picked the jump cutoffs (3.3% on 2nd attempts and 1.3% on 3rd attempts), and found that equipment only matters on small 2nd-attempt jumps.
3. It didn't overfit. It got the same ROC-AUC (0.695) on the validation lifters and the test lifters. It learned true patterns and not errors.
4. The test was fair. The data was split by lifter, so the tree was always tested on people it had never seen.
5. It beat the baseline (0.695 vs. 0.685), and it gets the same result as LightGBM that attempt number and jump size matter most.

## What could be improved

Other modeling techniques we could have used:

1. Logistic regression - instead of yes/no questions, it gives each factor a coefficient. What this means is it shows exactly how much each factor changes the odds of making the lift, which would make the results even easier to explain.
2. Random forest - builds hundreds of decision trees on random parts of the data and averages them. It would be more accurate than one tree and less likely to overfit, but harder to explain.
3. k-nearest neighbors - predicts an attempt by looking at the most similar attempts in the data. It's simple, but slow with 3.4 million attempts.

## Future research questions

1. Why do equipped lifters miss more? Is it the suit and shirt, stricter judging on depth and touching the chest, or do equipped lifters just go for heavier attempts?
2. Does a bad squat carry over? If a lifter misses on squat, how much does it hurt their bench and deadlift later in the day?
3. Do lifters take bigger risks when a medal or record is on the line? And do those risky attempts get made less often?
4. Do experienced lifters pick better jumps? Does a lifter with 20 meets choose safer, smarter