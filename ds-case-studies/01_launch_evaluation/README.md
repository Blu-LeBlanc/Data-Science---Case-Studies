# Case 1 · Launch Evaluation

> **Prompt:** "We're launching *Express Delivery* (pay a fee for priority dispatch) to 50% of users in a
> food-delivery marketplace. How would you know it's working?"

**What it tests:** experiment design, trustworthiness checks, metric choice, variance reduction, and
judgment about marketplace side-effects.

## Data (`data/`)
| file | grain | notes |
|---|---|---|
| `users.csv` | 1 row / user | `treatment` (random 50/50), pre-period orders & revenue, platform, city tier, tenure |
| `daily_activity.csv` | user × day (only days with orders) | orders, revenue, avg delivery minutes, cancellations over a 14-day test |

## Framework used in `solution.py`
0. **Design** - success metric, guardrails, MDE and sample-size calculation
1. **Validity** - sample-ratio mismatch (SRM) test, covariate balance
2. **Primary metric** - difference in means with CIs; winsorize heavy-tailed revenue
3. **Variance reduction** - CUPED using the pre-period covariate
4. **Guardrails** - delivery time, cancellation rate
5. **Durability** - novelty effect; look at the late-test lift, not the headline
6. **Heterogeneity** - pre-specified cuts with multiple-comparison correction
7. **Decision** - ship / iterate / don't ship, plus what *wasn't* measured (supply-side interference → switchback test)

## Things to say in an interview
- User-level randomization in a two-sided marketplace violates SUTVA: treated users consume courier capacity
  that control users also need. Propose a switchback or geo test for the market-level effect.
- A significant headline lift with a decaying daily curve and worsening guardrails is *not* an automatic ship.
