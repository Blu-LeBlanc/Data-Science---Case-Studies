"""Case 2 data: e-commerce app, daily orders / conversion suddenly drop on day 70.

Grain: date x platform x country x app_version x channel, with funnel counts.

Planted ground truth:
  REAL CAUSE   : Android app v5.2 (rolled out starting day 70) breaks the payment step
                 for local payment methods in BR (Pix) and DE (SEPA). Checkout->order
                 conversion for android/5.2/{BR,DE} falls by ~70%.
  RED HERRINGS : * strong day-of-week seasonality (weekend dip) -> naive WoW misleads
                 * paid_social traffic +35% from day 65 (lower converting) -> small mix-shift
                 * a slow UK traffic decline (organic) unrelated to the drop
"""
import numpy as np, pandas as pd, pathlib
rng = np.random.default_rng(7)
OUT = pathlib.Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)

DAYS, DROP_DAY = 100, 70
start = pd.Timestamp("2026-07-01")
platforms = {"ios": 0.40, "android": 0.40, "web": 0.20}
countries = {"US": 0.40, "UK": 0.20, "DE": 0.20, "BR": 0.20}
channels = {"organic": 0.35, "paid_search": 0.25, "paid_social": 0.15, "email": 0.15, "direct": 0.10}
ch_conv = {"organic": 1.0, "paid_search": 0.9, "paid_social": 0.55, "email": 1.3, "direct": 1.4}
c_conv = {"US": 1.1, "UK": 1.0, "DE": 0.95, "BR": 0.8}
p_conv = {"ios": 1.15, "android": 0.95, "web": 0.85}
dow_mult = np.array([1.0, 1.0, 1.0, 1.02, 1.05, 0.85, 0.80])   # Mon..Sun traffic

rows = []
for d in range(DAYS):
    date = start + pd.Timedelta(days=d)
    dow = date.dayofweek
    for p, pw in platforms.items():
        # android version mix: 5.2 rolls out from DROP_DAY, ramping to 80% over 5 days
        if p == "android":
            share52 = 0 if d < DROP_DAY else min(.8, .1 + .15 * (d - DROP_DAY))
            versions = {"5.1": 1 - share52, "5.2": share52}
        elif p == "ios":
            versions = {"8.1": .3, "8.2": .7}
        else:
            versions = {"web": 1.0}
        for c, cw in countries.items():
            for ch, chw in channels.items():
                w_ch = chw
                if ch == "paid_social" and d >= 65: w_ch *= 1.35
                uk_decay = (1 - 0.003 * d) if (c == "UK" and ch == "organic") else 1.0
                base = 60000 * pw * cw * w_ch * dow_mult[dow] * uk_decay 
                for v, vw in versions.items():
                    sessions = rng.poisson(base * vw / 2)        # scaled down for file size
                    if sessions == 0: continue
                    # funnel step probabilities
                    cvr = 0.05 * ch_conv[ch] * c_conv[c] * p_conv[p]
                    p_view, p_cart, p_pay = 0.70, 0.25, 0.62    # baseline funnel step rates
                    p_checkout = min(.95, cvr / (p_view * p_cart * p_pay))
                    if p == "android" and v == "5.2" and c in ("BR", "DE"):
                        p_pay *= 0.30                              # <- THE BUG
                    pv = rng.binomial(sessions, p_view)
                    ca = rng.binomial(pv, p_cart)
                    co = rng.binomial(ca, p_checkout)
                    od = rng.binomial(co, p_pay)
                    rows.append((date, p, c, v, ch, sessions, pv, ca, co, od))

df = pd.DataFrame(rows, columns=["date", "platform", "country", "app_version", "channel",
                                 "sessions", "product_views", "add_to_cart", "checkout_start", "orders"])
df["revenue"] = df.orders * rng.lognormal(3.6, 0.2, len(df))
df.to_csv(OUT / "funnel_daily.csv", index=False)

# release log: the kind of context an analyst would ask for (or find in a changelog)
pd.DataFrame({"date": [start + pd.Timedelta(days=x) for x in (30, 65, 70, 85)],
              "event": ["iOS 8.2 release", "Paid social budget increase", "Android 5.2 staged rollout begins",
                        "Homepage banner test ended"]}).to_csv(OUT / "release_log.csv", index=False)
print(df.shape, "orders total:", df.orders.sum())
