# Case 2 · Root Cause Analysis

> **Prompt:** "Daily orders dropped suddenly about 10 weeks into our data. Why?"

**What it tests:** structured hypothesis generation, funnel thinking, segmentation, separating
correlation from cause, and not being fooled by seasonality or mix shift.

## Data (`data/`)
| file | grain | notes |
|---|---|---|
| `funnel_daily.csv` | date × platform × country × app_version × channel | sessions → product views → add-to-cart → checkout → orders, revenue |
| `release_log.csv` | event | the context you'd ask an engineer/PM for |

## Framework used in `solution.py`
1. **Confirm and size the drop** with weekday-aligned windows (so the weekend dip cancels out)
2. **Funnel step** - which step's conversion broke? (rules out demand/tracking issues)
3. **Expected-vs-actual by segment** - counterfactual from pre-period rates by (platform, country, channel)
4. **Interaction drill-down** - single dimensions "partially" explain; the combination explains everything
5. **Causal check** - new vs old app version in the same market and period (DiD-style ratio of ratios)
6. **Dose-response** - loss scales with rollout share of the new version
7. **Red herrings** - mix-shift decomposition (paid social), seasonality, a slow unrelated decline
8. **Impact and actions** - rollback, hotfix, monitoring, post-mortem

## Checklist of hypothesis families (internal, external, data, mix, seasonality, product, competitor)
Run through these *out loud* in an interview before diving into numbers.
