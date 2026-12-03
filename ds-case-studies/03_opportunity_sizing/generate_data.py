"""Case 3 data: which of 4 candidate features should engineering build this quarter?

Files
  users.csv       150k-user sample of ~2M active users (behaviour in trailing 90 days / 12 months)
  past_launches.csv  16 previously shipped features with BOTH a naive (adopters vs non-adopters)
                  and a holdout-experiment effect estimate. Naive estimates are inflated by
                  selection bias, especially for 'save_for_later' type features.
  candidates.csv  The 4 projects, engineering cost, and what each one acts on.

Candidates
  A  Search spell-correction / "did you mean"   acts on zero-result searches   (family: search_fix)
  B  Free-shipping progress bar in cart         acts on shipping-step abandons (family: checkout_nudge)
  C  Proactive order-tracking notifications     acts on 'where is my order' tickets (family: notifications)
  D  Wishlist / save-for-later                  acts on all active users       (family: save_for_later)
"""
import numpy as np, pandas as pd, pathlib
rng = np.random.default_rng(11)
OUT = pathlib.Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)

N_SAMPLE, N_POP = 150_000, 2_000_000
lat = rng.lognormal(0, .7, N_SAMPLE)                      # engagement
users = pd.DataFrame({
    "user_id": np.arange(N_SAMPLE),
    "orders_12m": rng.poisson(lat * 4.5),
    "aov": rng.lognormal(3.75, .35, N_SAMPLE).round(2),
    "searches_90d": rng.poisson(lat * 9),
    "carts_90d": rng.poisson(lat * 2.0),
})
users["zero_result_searches_90d"] = rng.binomial(users.searches_90d, 0.14)
users["shipping_step_abandons_90d"] = rng.binomial(users.carts_90d, 0.22)
late = rng.binomial(1, 0.18, N_SAMPLE)                    # users with a late order recently
users["wismo_tickets_90d"] = rng.poisson(0.08 + 0.9 * late * (users.orders_12m > 0))
users["uses_app"] = rng.binomial(1, 0.7, N_SAMPLE)
users.to_csv(OUT / "users.csv", index=False)

# ---- past launches (what happened to analogous features) --------------------------------
# effect_per_exposed_unit (holdout) is the causal estimate: incremental orders (or tickets avoided)
# per exposed event (family-specific unit). naive_effect uses adopters vs non-adopters.
spec = {  # family: (unit, holdout mean, holdout sd, naive multiplier, adoption mean)
    "search_fix":       ("incremental orders per zero-result search",  0.045, 0.012, 1.8,  0.55),
    "checkout_nudge":   ("incremental orders per shipping-step abandon", 0.070, 0.020, 2.0, 0.80),
    "notifications":    ("tickets avoided per WISMO ticket",            0.35,  0.07,  1.3,  0.65),
    "save_for_later":   ("incremental orders per active user-year",     0.015, 0.008, 12.0, 0.09),
}
rows = []
for fam, (unit, mu, sd, naive_mult, adopt) in spec.items():
    for i in range(4):
        true = max(0.002, rng.normal(mu, sd))
        rows.append({"feature": f"{fam}_v{i+1}", "family": fam, "unit": unit,
                     "launched": f"202{3 + i//2}-0{1 + 3*(i%2)}",
                     "adoption_rate": float(np.clip(rng.normal(adopt, .08), .02, .95)).__round__(3),
                     "holdout_effect": round(true, 4),
                     "naive_effect": round(true * naive_mult * rng.uniform(.85, 1.15), 4),
                     "effect_decay_after_30d": round(rng.uniform(.65, .95), 2)})   # share of effect retained
pd.DataFrame(rows).to_csv(OUT / "past_launches.csv", index=False)

pd.DataFrame({
    "project": ["A", "B", "C", "D"],
    "name": ["Search spell-correction", "Free-shipping progress bar", "Proactive tracking notifications", "Wishlist / save-for-later"],
    "family": ["search_fix", "checkout_nudge", "notifications", "save_for_later"],
    "eng_weeks": [24, 10, 36, 60],
    "exposure_column": ["zero_result_searches_90d", "shipping_step_abandons_90d", "wismo_tickets_90d", "ACTIVE_USERS"],
    "value_per_unit": ["order_margin", "order_margin", "ticket_cost", "order_margin"],
}).to_csv(OUT / "candidates.csv", index=False)
print("done; users:", users.shape)
