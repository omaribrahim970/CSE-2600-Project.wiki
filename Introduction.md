# Go Heavy or Go Home: Predicting Powerlifting Attempt Success

**CSE 2600 Final Project** · Omar Ibrahim · Sarv Machiraju · Divyansh Raghuvanshi

## Problem statement

Can we predict whether a powerlifter makes their 2nd or 3rd attempt, and how much do the attempt number and the size of the weight jump affect the chance of success?

## Context

In a powerlifting meet, each lifter gets three attempts at the squat, bench press, and deadlift. Their total is the sum of their best made attempt on each lift. Under IPF rules the weight can never go down between attempts, so before every attempt the lifter commits to a number. A small jump is a likely make. A big jump could win a medal or set a personal record, but it might be a miss. Missing all three attempts on one lift means "bombing out": the lifter gets no total and is out of the competition.

The stakes are high. In our data, 2nd attempts are made 80–88% of the time depending on the lift, but 3rd attempts drop to 65% on squat, 60% on deadlift, and 49% on bench.

## Why this matters

Attempt selection is a clean, real-world example of decision-making under risk. Most risky decisions, such as investments or business bets, have messy outcomes that are hard to measure. In powerlifting the decision is a single number (the weight on the bar), the outcome is binary (made or missed), and it is judged by referees under fixed rules. OpenPowerlifting records millions of these decisions, which lets us measure how the size of a risk relates to success. The results also have practical value: coaches choose attempts for their lifters at every meet, mostly by experience.

## Research questions

1. **Prediction:** Can we predict whether a lifter makes their 2nd or 3rd attempt using only information known before the attempt?
2. **Attempt and jump:** How do the attempt number and the size of the jump relate to success, and does this differ by lift?
3. **Model choice:** On lifters the model has never seen, does a simple, readable decision tree or a gradient boosting model (LightGBM) predict better?

## Table of contents

1. [[Introduction]] (this page)
2. [[Data]]: source, features, and pre-processing
3. [[Modeling Techniques]]: decision tree and LightGBM, and why we chose them
4. [[Results]]: metrics, visualizations, and model comparison
5. [[Discussion]]: what went well, what to improve, and future research

**Code:** [link to repo folder or main scripts]