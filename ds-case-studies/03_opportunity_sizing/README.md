# Case 3 · Opportunity Sizing

> **Prompt:** "We have ~70 engineer-weeks this quarter and four candidate projects. Which are worth building?"

**What it tests:** building a defensible value estimate from existing data, propagating uncertainty,
and turning it into a build recommendation under a capacity constraint.

## Data (`data/`)
| file | notes |
|---|---|
| `users.csv` | 150k-user sample of ~2M actives: searches, zero-result searches, carts, shipping-step abandons, WISMO tickets, AOV |
| `past_launches.csv` | 16 past launches with **naive** (adopter vs non-adopter) and **holdout-experiment** effects |
| `candidates.csv` | projects A-D with engineering cost and what each one acts on |

## Framework used in `solution.py`
`Value = reach × effect per exposed unit × durability × $ per unit × (1 − execution risk)`
1. **Reach** from first-party data, scaled to the full population, with bootstrap CIs
2. **Effect** from *holdout* experiments of analogous launches only (naive estimates are selection-biased)
3. **Monte Carlo** over all inputs → P10 / P50 / P90 NPV, P(NPV > 0), NPV per engineer-week
4. **Sensitivity** - which assumption drives the answer (so you know what to validate)
5. **Portfolio** - best subset of projects within the capacity limit
