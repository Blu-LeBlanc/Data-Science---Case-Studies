"""Case 1 data: A/B test of a new "Express Delivery" option on a food-delivery marketplace.

Planted ground truth (so you can check your analysis):
  * True effect on orders/user: +4% at launch, decaying (novelty effect) toward +1.5%
  * Heavy users (pre-period) respond more than light users
  * Guardrail: avg delivery time gets ~1.5 min worse, cancellation rate +0.4pp
  * Pre-period spend is highly predictive of in-test spend (CUPED helps a lot)
  * Revenue per user is heavy-tailed (a few whales)
"""
import numpy as np, pandas as pd, pathlib

rng = np.random.default_rng(42)
OUT = pathlib.Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)

N, DAYS = 60_000, 14
users = pd.DataFrame({"user_id": np.arange(N)})
users["platform"] = rng.choice(["ios", "android", "web"], N, p=[.45, .40, .15])
users["city_tier"] = rng.choice(["large", "mid", "small"], N, p=[.5, .3, .2])
users["tenure_days"] = rng.gamma(2.0, 180, N).astype(int)
latent = rng.lognormal(0, 0.8, N)                                # latent engagement
users["pre_orders"] = rng.poisson(latent * 2.0)                  # 14d before test
users["pre_revenue"] = users.pre_orders * rng.lognormal(3.0, 0.4, N)
users["treatment"] = rng.binomial(1, 0.5, N)

heavy = (latent > np.median(latent)).astype(int)
base_rate = latent * 2.0 / DAYS                                  # orders per day
trt = users.treatment.values

rows = []
for d in range(1, DAYS + 1):
    novelty = 0.015 + 0.025 * np.exp(-(d - 1) / 3.0)             # 4% -> 1.5%
    lift = trt * novelty * (1 + 0.5 * heavy)                     # heavy users respond more
    n_orders = rng.poisson(base_rate * (1 + lift))
    has = n_orders > 0
    aov = rng.lognormal(3.0, 0.4, has.sum())
    dt = rng.normal(34 + 1.5 * trt[has], 8)
    cancel = rng.binomial(n_orders[has], 0.03 + 0.004 * trt[has])
    rows.append(pd.DataFrame({"user_id": users.user_id.values[has], "day": d,
                              "orders": n_orders[has], "revenue": n_orders[has] * aov,
                              "avg_delivery_min": dt, "cancellations": cancel}))
daily = pd.concat(rows, ignore_index=True)
whales = rng.choice(N, 40, replace=False)                        # corporate accounts
daily.loc[daily.user_id.isin(whales), "revenue"] *= 12

users.to_csv(OUT / "users.csv", index=False)
daily.to_csv(OUT / "daily_activity.csv", index=False)
print("users", users.shape, "daily", daily.shape)
