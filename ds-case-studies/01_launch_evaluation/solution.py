"""Case 1 solution: Launch evaluation of 'Express Delivery' (user-level A/B test)."""
import numpy as np, pandas as pd, pathlib
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
users = pd.read_csv(HERE / "data/users.csv")
daily = pd.read_csv(HERE / "data/daily_activity.csv")
rng = np.random.default_rng(0)

def hdr(t): print(f"\n{'='*70}\n{t}\n{'='*70}")

# ---------------------------------------------------------------- 0. Design
hdr("0. Experiment design: how big a test do we need?")
def n_per_arm(sd, mde_abs, alpha=.05, power=.8):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * (z * sd / mde_abs) ** 2))
# use pre-period orders as a proxy for variance of the primary metric
sd, mu = users.pre_orders.std(), users.pre_orders.mean()
for rel in (.01, .02, .03, .05):
    print(f"  MDE {rel:>4.0%} relative -> {n_per_arm(sd, mu*rel):>8,} users/arm")
print(f"  We ran with ~{len(users)//2:,}/arm -> can detect ~2-3% lifts on orders/user.")

# --------------------------------------------------------------- 1. Validity
hdr("1. Trustworthiness checks (SRM + covariate balance)")
n_t, n_c = users.treatment.sum(), (1 - users.treatment).sum()
chi2, p_srm = stats.chisquare([n_t, n_c], [len(users) / 2] * 2)
print(f"  Sample ratio: treat={n_t:,} control={n_c:,}  chi2 p={p_srm:.3f}  -> {'OK' if p_srm>.001 else 'SRM!!'}")
for c in ["pre_orders", "pre_revenue", "tenure_days"]:
    t = users[users.treatment == 1][c]; k = users[users.treatment == 0][c]
    print(f"  Balance on {c:<12} p={stats.ttest_ind(t, k, equal_var=False).pvalue:.3f}")

# ------------------------------------------------- 2. Build user-level outcome
agg = daily.groupby("user_id").agg(orders=("orders", "sum"), revenue=("revenue", "sum"),
                                   cancellations=("cancellations", "sum"),
                                   dt_weighted=("avg_delivery_min", "mean")).reset_index()
df = users.merge(agg, on="user_id", how="left")
df[["orders", "revenue", "cancellations"]] = df[["orders", "revenue", "cancellations"]].fillna(0)

def effect(y, label, df=df, rel=True):
    t, c = df.loc[df.treatment == 1, y], df.loc[df.treatment == 0, y]
    diff = t.mean() - c.mean()
    se = np.sqrt(t.var() / len(t) + c.var() / len(c))
    p = 2 * (1 - stats.norm.cdf(abs(diff / se)))
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    print(f"  {label:<34} ctrl={c.mean():8.3f}  diff={diff:+7.3f} ({diff/c.mean():+6.2%})  "
          f"95% CI [{lo/c.mean():+.2%}, {hi/c.mean():+.2%}]  p={p:.4f}")
    return diff, se

hdr("2. Primary metrics (naive difference in means)")
effect("orders", "Orders / user")
effect("revenue", "Revenue / user (raw, heavy-tailed)")
cap = df.revenue.quantile(.999)
df["revenue_w"] = df.revenue.clip(upper=cap)
effect("revenue_w", "Revenue / user (winsorized 99.9%)")

# ---------------------------------------------------------------- 3. CUPED
hdr("3. Variance reduction with CUPED (pre-period covariate)")
def cuped(y, x):
    theta = np.cov(df[y], df[x])[0, 1] / df[x].var()
    return df[y] - theta * (df[x] - df[x].mean())
df["orders_cuped"] = cuped("orders", "pre_orders")
df["revenue_cuped"] = cuped("revenue_w", "pre_revenue")
d0, s0 = effect("orders", "Orders / user (no CUPED)")
d1, s1 = effect("orders_cuped", "Orders / user (CUPED)")
print(f"  -> Std. error shrinks by {1 - s1/s0:.0%}  (equivalent to {(s0/s1)**2:.1f}x more traffic)")
effect("revenue_cuped", "Revenue / user (winsor + CUPED)")

# ---------------------------------------------------------- 4. Guardrails
hdr("4. Guardrail metrics")
df["cancel_rate"] = np.where(df.orders > 0, df.cancellations / df.orders.replace(0, np.nan), np.nan)
orders_level = daily.merge(users[["user_id", "treatment"]], on="user_id")
dt = orders_level.groupby("treatment").apply(
    lambda g: np.average(g.avg_delivery_min, weights=g.orders), include_groups=False)
cr = orders_level.groupby("treatment").apply(
    lambda g: g.cancellations.sum() / g.orders.sum(), include_groups=False)
print(f"  Avg delivery time: control={dt[0]:.1f} min, treat={dt[1]:.1f} min  (+{dt[1]-dt[0]:.1f} min)")
print(f"  Cancellation rate: control={cr[0]:.2%}, treat={cr[1]:.2%}  (+{(cr[1]-cr[0])*100:.2f}pp)")
x = orders_level.groupby("treatment")[["cancellations", "orders"]].sum()
z, pz = stats.chi2_contingency(np.c_[x.cancellations, x.orders - x.cancellations])[:2]
print(f"  Cancellation difference chi2 p={pz:.4f}")

# ------------------------------------------------------ 5. Novelty effect
hdr("5. Novelty effect: is the lift durable?")
arm_n = users.treatment.value_counts().sort_index()
dd = orders_level.groupby(["day", "treatment"]).orders.sum().unstack().div(arm_n.values)
dd["lift"] = dd[1] / dd[0] - 1
dd["lift_smooth"] = dd.lift.rolling(3, center=True, min_periods=1).mean()   # daily lift is noisy
def window_lift(days):
    g = orders_level[orders_level.day.isin(days)].groupby("treatment").orders.sum() / arm_n
    return g[1] / g[0] - 1
print(f"  Lift days 1-3 : {window_lift(range(1, 4)):+.2%}")
print(f"  Lift days 4-7 : {window_lift(range(4, 8)):+.2%}")
print(f"  Lift days 8-14: {window_lift(range(8, 15)):+.2%}   <- closest to steady state")
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(dd.index, dd.lift * 100, "o", alpha=.4, label="daily")
ax.plot(dd.index, dd.lift_smooth * 100, lw=2, label="3-day smooth")
ax.axhline(0, c="grey", lw=.5); ax.legend()
ax.set(xlabel="Experiment day", ylabel="Lift in orders/user (%)", title="Novelty effect: lift decays over the test")
fig.tight_layout(); fig.savefig(FIG / "novelty_effect.png", dpi=130); plt.close(fig)

# ---------------------------------------------------- 6. Heterogeneity
hdr("6. Heterogeneous effects (pre-registered cuts only; Bonferroni-adjusted)")
df["segment"] = np.where(df.pre_orders >= df.pre_orders.median() + 1, "heavy (pre)", "light (pre)")
cuts = ["segment", "platform", "city_tier"]
alpha = .05 / sum(df[c].nunique() for c in cuts)
for c in cuts:
    for v, g in df.groupby(c):
        t, k = g[g.treatment == 1].orders, g[g.treatment == 0].orders
        p = stats.ttest_ind(t, k, equal_var=False).pvalue
        print(f"  {c:<10}={v:<12} lift={t.mean()/k.mean()-1:+6.2%}  p={p:.3f} {'*' if p<alpha else ''}")

# ---------------------------------------------------- 7. Recommendation
hdr("7. Recommendation")
print("""  - Experiment is valid (no SRM, balanced covariates).
  - Orders/user lift is statistically significant, but the DAILY lift decays: the
    steady-state effect is closer to the day 8-14 number, NOT the headline number.
  - Guardrails: delivery time and cancellation both degrade (cancel diff is significant).
    Express delivery is eating courier capacity -> interference risk between arms.
  - RECOMMEND: do not full-launch on headline lift. Extend the test 1-2 weeks to see the
    steady state, run a geo/time-switchback test to measure marketplace (supply-side)
    spillover, and size the lift in dollars net of courier cost before deciding.""")
