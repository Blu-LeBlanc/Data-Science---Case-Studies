"""Case 4 data: a past RANDOMIZED coupon campaign (50% got an $8 coupon, 50% did not).

Business question: next campaign we can only send coupons to 50% of customers
(100k of 200k). Who should get them?

Planted ground truth (hidden in data/truth_do_not_peek.csv):
  persuadables : price-sensitive customers (high promo_share) who are 'lapsing' (recency ~30-150d)
                 -> big positive uplift
  sure things  : frequent, very recent buyers -> buy anyway, tiny uplift (coupon is wasted margin)
  lost causes  : very long recency -> no response to anything
  sleeping dogs: promo-fatigued, disengaged email users -> slightly NEGATIVE uplift (unsubscribe/annoyance)
A response-prediction model ("who is most likely to buy?") picks the sure things, which is the trap.
"""
import numpy as np, pandas as pd, pathlib
rng = np.random.default_rng(2026)
OUT = pathlib.Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)

N = 200_000
lat = rng.lognormal(0, .6, N)
df = pd.DataFrame({"customer_id": np.arange(N)})
df["recency_days"] = np.clip(rng.gamma(1.6, 60, N) / np.sqrt(lat), 1, 720).round().astype(int)
df["frequency_12m"] = rng.poisson(lat * 4)
df["avg_order_value"] = (rng.lognormal(4.1, .35, N) * (0.8 + 0.2 * lat)).round(2)
df["tenure_months"] = rng.integers(1, 96, N)
df["promo_share"] = rng.beta(2, 4, N).round(3)                  # share of past orders bought on promo
df["promos_received_90d"] = rng.poisson(3, N)
df["email_open_rate"] = rng.beta(2, 3, N).round(3)
df["is_app_user"] = rng.binomial(1, .6, N)
df["region"] = rng.choice(["north", "south", "east", "west"], N)
df["treatment"] = rng.binomial(1, .5, N)

z = lambda s: (s - s.mean()) / s.std()
logit = (-2.3 + 0.55 * z(np.log1p(df.frequency_12m)) - 0.65 * z(np.log(df.recency_days))
         + 0.15 * z(df.email_open_rate) + 0.10 * df.is_app_user + rng.normal(0, .15, N))
p0 = 1 / (1 + np.exp(-logit))

mid_recency = np.exp(-((np.log(df.recency_days) - np.log(75)) / 0.75) ** 2)       # lapsing, not lost
price_sens = np.clip(df.promo_share / 0.4, 0, 1.6)
sure_thing = ((df.frequency_12m >= 6) & (df.recency_days < 25)).astype(float)
fatigue = ((df.promos_received_90d >= 5) & (df.email_open_rate < 0.25)).astype(float)
tau = (0.01 + 0.11 * mid_recency * price_sens) * (1 - 0.85 * sure_thing) - 0.03 * fatigue
p1 = np.clip(p0 + tau, 0.001, 0.99)
tau = p1 - p0                                                    # effective uplift after clipping

buy = rng.random(N) < np.where(df.treatment == 1, p1, p0)
order_value = (df.avg_order_value * rng.lognormal(0, .25, N)).round(2)
COUPON, MARGIN = 8.0, 0.35
df["purchase_30d"] = buy.astype(int)
df["order_value"] = np.where(buy, order_value, 0.0)
df["coupon_cost"] = np.where(buy & (df.treatment == 1), COUPON, 0.0)
df["profit"] = np.where(buy, order_value * MARGIN, 0.0) - df.coupon_cost
df.to_csv(OUT / "campaign.csv", index=False)
pd.DataFrame({"customer_id": df.customer_id, "p0": p0.round(4), "p1": p1.round(4), "true_uplift": tau.round(4)}
             ).to_csv(OUT / "truth_do_not_peek.csv", index=False)
print(df.shape, "ATE (purchase) = %.4f" % (df[df.treatment == 1].purchase_30d.mean() - df[df.treatment == 0].purchase_30d.mean()))
