# Case 4 · Target & Uplift

> **Prompt:** "We can only send 100k coupons next campaign. Who gets them?"

**What it tests:** causal reasoning (incremental effect, not propensity), uplift modelling, evaluation
without ground truth, and profit-based decision rules.

## Data (`data/`)
| file | notes |
|---|---|
| `campaign.csv` | 200k customers from a past **randomized** $8-coupon campaign: RFM-style features, `treatment`, `purchase_30d`, `order_value`, `profit` |
| `truth_do_not_peek.csv` | simulation ground truth (true uplift). Only used for grading at the very end |

## Framework used in `solution.py`
1. **Randomization checks and ATE** (and whether blasting everyone even pays off)
2. **Models** - naive response model vs T-learner vs X-learner (gradient boosting)
3. **Honest evaluation on an RCT holdout** - uplift by decile, Qini curve, policy value in $
4. **Profit-aware targeting** - `MARGIN·V·(p1−p0) − COUPON·p1`; stop where expected profit turns negative
5. **Profile** the persuadables vs the "sure things" a response model would pick
6. **Grade vs hidden truth** (rank correlation, oracle policy)
7. **Recommendation + caveats** (holdout group in every send, long-term effects, calibration)
