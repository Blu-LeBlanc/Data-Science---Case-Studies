"""Case 4 solution: who gets the 100k coupons? Response model vs uplift modelling + profit-aware targeting."""
import numpy as np, pandas as pd, pathlib
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC, HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import train_test_split
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data/campaign.csv")
truth = pd.read_csv(HERE / "data/truth_do_not_peek.csv")      # ONLY used to grade the models at the end
COUPON, MARGIN, BUDGET_FRAC = 8.0, 0.35, 0.5
FEATS = ["recency_days", "frequency_12m", "avg_order_value", "tenure_months", "promo_share",
         "promos_received_90d", "email_open_rate", "is_app_user"]
df = pd.get_dummies(df, columns=["region"], dtype=int)
FEATS += [c for c in df.columns if c.startswith("region_")]
def hdr(t): print(f"\n{'='*72}\n{t}\n{'='*72}")

train, test = train_test_split(df, test_size=0.4, random_state=0, stratify=df.treatment)
test = test.reset_index(drop=True); K = int(len(test) * BUDGET_FRAC)
trT, trC = train[train.treatment == 1], train[train.treatment == 0]

# ------------------------------------------------------------- 1. Randomization & ATE
hdr("1. Sanity checks and average effect (the campaign was randomized)")
for c in ["recency_days", "frequency_12m", "promo_share"]:
    print(f"  balance {c:<14} p={stats.ttest_ind(trT[c], trC[c]).pvalue:.3f}")
ate = trT.purchase_30d.mean() - trC.purchase_30d.mean()
dprof = trT.profit.mean() - trC.profit.mean()
print(f"  Purchase rate: control {trC.purchase_30d.mean():.2%}  treated {trT.purchase_30d.mean():.2%}  (ATE {ate:+.2%})")
print(f"  Profit/customer: control ${trC.profit.mean():.2f}  treated ${trT.profit.mean():.2f}  (incremental {dprof:+.2f})")
print("  => Sending to EVERYONE: " + ("profitable on average, " if dprof > 0 else "NOT profitable, ") +
      "but the average hides who is driving it. Look at heterogeneity.")

# ---------------------------------------------------------------- 2. Models
hdr("2. Models: response (naive) vs uplift (T-learner, X-learner)")
gb = dict(max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
Xte = test[FEATS]
# (a) NAIVE: P(purchase | treated)  - "who is most likely to buy if we send a coupon?"
m_resp = HGBC(**gb).fit(trT[FEATS], trT.purchase_30d); s_resp = m_resp.predict_proba(Xte)[:, 1]
# (b) T-learner: separate outcome models per arm
m1 = HGBC(**gb).fit(trT[FEATS], trT.purchase_30d); m0 = HGBC(**gb).fit(trC[FEATS], trC.purchase_30d)
p1, p0 = m1.predict_proba(Xte)[:, 1], m0.predict_proba(Xte)[:, 1]; s_T = p1 - p0
# (c) X-learner: impute individual effects, regress them, blend with propensity (=0.5 in an RCT)
d1 = trT.purchase_30d - m0.predict_proba(trT[FEATS])[:, 1]
d0 = m1.predict_proba(trC[FEATS])[:, 1] - trC.purchase_30d
t1 = HGBR(**gb).fit(trT[FEATS], d1); t0 = HGBR(**gb).fit(trC[FEATS], d0)
s_X = 0.5 * t1.predict(Xte) + 0.5 * t0.predict(Xte)
rng = np.random.default_rng(0); s_rand = rng.random(len(test))
scores = {"random": s_rand, "response model": s_resp, "T-learner": s_T, "X-learner": s_X}

# ------------------------------------------------------- 3. Honest evaluation on RCT holdout
def inc_effect(sel, col):
    """Incremental total of `col` from treating the selected customers, estimated from the RCT holdout."""
    g = test.iloc[sel]; t, c = g[g.treatment == 1][col], g[g.treatment == 0][col]
    return (t.mean() - c.mean()) * len(g)

def curve(score, col, n=50):
    order = np.argsort(-score); fr = np.linspace(0.02, 1, n)
    return fr, np.array([inc_effect(order[:int(f * len(test))], col) for f in fr])

hdr("3. Evaluation on the held-out randomized test set")
print("  Uplift by score decile (treated minus control purchase rate; should DECREASE for a good model):")
dec = pd.DataFrame({name: pd.qcut(-pd.Series(s).rank(method="first"), 10, labels=False) for name, s in scores.items()})
tab = {}
for name in ["response model", "T-learner", "X-learner"]:
    r = []
    for q in range(10):
        g = test[dec[name] == q]
        r.append(g[g.treatment == 1].purchase_30d.mean() - g[g.treatment == 0].purchase_30d.mean())
    tab[name] = r
print(pd.DataFrame(tab, index=[f"d{q+1}" for q in range(10)]).T.to_string(float_format=lambda v: f"{v:+.3f}"))

def auuc(score):
    fr, y = curve(score, "purchase_30d"); rnd = fr * inc_effect(np.arange(len(test)), "purchase_30d")
    return np.trapezoid(y - rnd, fr)
print("\n  Qini-style area vs random (higher = better ranking of true effects):")
for k, s in scores.items(): print(f"    {k:<15} {auuc(s):8.1f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, s in scores.items():
    fr, y = curve(s, "purchase_30d"); ax[0].plot(fr * 100, y, label=k)
    fr, y = curve(s, "profit"); ax[1].plot(fr * 100, y, label=k)
ax[0].set(title="Qini curve: incremental purchases", xlabel="% of customers targeted", ylabel="incremental purchases")
ax[1].set(title="Incremental PROFIT vs % targeted", xlabel="% of customers targeted", ylabel="incremental profit ($)")
ax[1].axhline(0, c="grey", lw=.6); ax[1].axvline(BUDGET_FRAC * 100, ls="--", c="k", lw=.6); ax[0].legend()
fig.tight_layout(); fig.savefig(FIG / "qini_and_profit.png", dpi=130); plt.close(fig)

# ----------------------------------------------- 4. Profit-aware targeting under the budget
hdr(f"4. Profit-aware targeting: budget = {K:,} of {len(test):,} test customers")
# expected incremental profit of coupon for customer i: MARGIN*V*(p1-p0) - COUPON*p1
V = test.avg_order_value.values
exp_profit = MARGIN * V * (p1 - p0) - COUPON * p1
test["exp_profit"] = exp_profit
order = np.argsort(-exp_profit)
best_k = int(np.argmax(np.cumsum(np.sort(exp_profit)[::-1])) + 1)
print(f"  Model says only {(exp_profit > 0).sum():,} customers have positive expected incremental profit;")
print(f"  cumulative-profit-maximising k = {best_k:,} (budget cap {K:,}).")
final_k = min(K, best_k)

def policy_value(sel): return inc_effect(sel, "profit")

pol = {
    "Send to nobody": np.array([], dtype=int),
    "Send to everyone": np.arange(len(test)),
    "Random 50%": np.argsort(-s_rand)[:K],
    "Top 50% by response model": np.argsort(-s_resp)[:K],
    "Top 50% by T-learner uplift": np.argsort(-s_T)[:K],
    "Top 50% by X-learner uplift": np.argsort(-s_X)[:K],
    f"Profit-aware (k={final_k:,})": order[:final_k],
}
truth_te = truth.set_index("customer_id").loc[test.customer_id]
print(f"\n  {'policy':<32}{'sent':>8}{'incr. profit (RCT est.)':>26}{'$ / coupon sent':>18}")
for name, sel in pol.items():
    v = policy_value(sel) if len(sel) else 0.0
    print(f"  {name:<32}{len(sel):>8,}{v:>26,.0f}{(v/len(sel) if len(sel) else 0):>18.2f}")
# bootstrap CI for headline comparison: uplift policy vs response policy
def boot_gap(selA, selB, B=300):
    gaps = []
    for _ in range(B):
        idx = rng.integers(0, len(test), len(test)); w = np.bincount(idx, minlength=len(test))
        def val(sel):
            g = test.iloc[sel]; wi = w[sel]; t = g.treatment.values == 1
            return (np.average(g.profit[t], weights=wi[t]) - np.average(g.profit[~t], weights=wi[~t])) * len(sel)
        gaps.append(val(selA) - val(selB))
    return np.percentile(gaps, [2.5, 97.5])
lo, hi = boot_gap(pol["Top 50% by T-learner uplift"], pol["Top 50% by response model"])
print(f"\n  T-learner minus response-model policy: 95% bootstrap CI for extra profit = [${lo:,.0f}, ${hi:,.0f}]")

# --------------------------------------------- 5. Who are the persuadables?
hdr("5. Profile: who gets targeted by the uplift model vs the response model?")
test["grp"] = "rest"; test.loc[pol["Top 50% by T-learner uplift"][:K // 5], "grp"] = "top-uplift 10%"
test.loc[pol["Top 50% by response model"][:K // 5], "grp"] = "top-response 10%"
print(test[test.grp != "rest"].groupby("grp")[["recency_days", "frequency_12m", "promo_share", "promos_received_90d", "email_open_rate"]]
      .mean().round(2).to_string())
print("  => Response model chases recent, frequent buyers (sure things). Uplift model finds lapsing,")
print("     price-sensitive customers the coupon actually changes.")

# --------------------------------------------- 6. Grade against hidden truth
hdr("6. Grading against the simulation's hidden ground truth (not available in real life)")
for name in ["response model", "T-learner", "X-learner"]:
    print(f"  Spearman(score, true uplift): {name:<15} {stats.spearmanr(scores[name], truth_te.true_uplift)[0]:+.2f}")
orac = np.argsort(-(MARGIN * V * truth_te.true_uplift.values - COUPON * truth_te.p1.values))[:final_k]
print(f"  Oracle policy incremental profit (RCT est.): ${inc_effect(orac, 'profit'):,.0f}")

hdr("7. Recommendation")
print("""  - Target by predicted INCREMENTAL profit, not by propensity to buy. Cap at the profitable k even if
    budget remains; unspent coupons are not a cost.
  - Model is trained on a randomized campaign, so the estimates are causal; keep a random holdout (~5-10%)
    in every future send to monitor uplift drift and re-train.
  - Caveats: 30-day window only (pull-forward/long-term value unknown), coupon level held fixed, need
    a calibration check before using absolute $ estimates for budgeting.""")
