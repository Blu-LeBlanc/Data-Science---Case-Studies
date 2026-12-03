# Data Science Interview Case Studies: 4 Types, Solved End-to-End in Python

Each folder is a self-contained case study: a business prompt, a **synthetic dataset with planted ground
truth**, and a fully worked analysis that you can check against what was planted.

| # | Case type | Scenario | Key techniques | Headline result |
|---|---|---|---|---|
| 1 | **Launch Evaluation** | A/B test of "Express Delivery" on a marketplace | SRM, power/MDE, CUPED, guardrails, novelty effect, HTE | Headline lift (+3%) hides a decay to ~+2% and worse guardrails |
| 2 | **Root Cause Analysis** | Orders suddenly drop ~7% | Funnel, expected-vs-actual, interaction drill-down, DiD, dose-response, mix-shift | Android 5.2 payment bug in BR/DE explains ~100% of the gap |
| 3 | **Opportunity Sizing** | 4 candidate features, 70 eng-weeks | Monte Carlo NPV, holdout vs naive effects, sensitivity, portfolio selection | Build A+B+C; wishlist's naive value is ~12× overstated |
| 4 | **Target & Uplift** | 100k coupons for 200k customers | T/X-learners, Qini, profit-aware policy, RCT policy evaluation | Uplift policy earns ~$32k vs −$17k for a response model on the same data slice |

## Run it
```bash
pip install -r requirements.txt
bash run_all.sh              # regenerates data, runs all solutions, writes output.txt + figures/ per case
# or one case:
cd 04_target_and_uplift && python3 generate_data.py && python3 solution.py
```

## Practice mode
Read only the case `README.md` (prompt + data dictionary), open the data, and solve it yourself before
reading `solution.py`. The generator docstrings contain the planted ground truth: check your answer afterwards.

## Reusable interview frameworks
- **Launch eval:** hypothesis → metrics (primary / guardrail / diagnostic) → design (unit, size, duration) → validity → analysis → decision
- **RCA:** confirm real → size → funnel step → segment → interaction → mechanism → quantify → act
- **Sizing:** reach × adoption/effect × value × durability − cost, with uncertainty and sensitivity
- **Uplift:** randomized data → uplift model → evaluate on holdout → optimise on *incremental profit* under budget

## Using real data to extend this (names from memory; verify availability and licences yourself)
- Uplift: Criteo Uplift Prediction dataset; Hillstrom "MineThatData" email campaign dataset
- RCA / funnel / sizing: Olist Brazilian e-commerce dataset; Instacart market-basket dataset
- A/B testing: the Cookie Cats mobile-game A/B dataset on Kaggle

## Honest limitations
Data is synthetic and cleaner than real data (no missing values, logging bugs, or identity-resolution issues).
Planted effects are stronger than most real ones. The point is to demonstrate method and judgment, so mention
in interviews what messiness you'd expect in production data.
