"""Case 3 solution: opportunity sizing & build/no-build recommendation under uncertainty."""
import itertools, numpy as np, pandas as pd, pathlib
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
users = pd.read_csv(HERE / "data/users.csv")
past = pd.read_csv(HERE / "data/past_launches.csv")
cand = pd.read_csv(HERE / "data/candidates.csv")
rng = np.random.default_rng(1)

# ---- business assumptions (state them explicitly in an interview) -----------------------
N_POP, N_SAMPLE = 2_000_000, len(users); SCALE = N_POP / N_SAMPLE
CONTRIB_MARGIN = 0.22          # contribution margin on GMV
TICKET_COST = (4.5, 6.5)       # $ per support ticket (uniform range)
ENG_WEEK_COST = 4_000          # fully loaded $ per engineer-week
MAINT = 0.15                   # yearly maintenance as % of build cost
DISC, YEARS = 0.10, 3
EXEC_RISK = 0.10               # prob. the project ships late/broken and delivers ~0
CAPACITY = 70                  # engineer-weeks available this quarter
SIMS = 20_000
def hdr(t): print(f"\n{'='*72}\n{t}\n{'='*72}")

# --------------------------------------------------------------- 1. Exposure
hdr("1. Reach: how many 'exposure units' per year does each project act on?")
def exposure(col, idx):
    u = users.iloc[idx]
    if col == "ACTIVE_USERS":
        units = len(u) * SCALE; aov = u.aov[u.orders_12m > 0].mean()
    else:
        w = u[col]; units = w.sum() * 4 * SCALE                            # 90d -> 12m
        aov = np.average(u.aov, weights=w) if w.sum() > 0 else u.aov.mean()
    return units, aov
B = 300
boot = {r.project: np.array([exposure(r.exposure_column, rng.integers(0, N_SAMPLE, N_SAMPLE)) for _ in range(B)])
        for r in cand.itertuples()}
for r in cand.itertuples():
    u = boot[r.project][:, 0]
    pct = (users[r.exposure_column] > 0).mean() if r.exposure_column != "ACTIVE_USERS" else 1.0
    print(f"  {r.project} {r.name:<34} {np.mean(u)/1e6:6.2f}M units/yr  (95% CI {np.percentile(u,2.5)/1e6:.2f}-{np.percentile(u,97.5)/1e6:.2f}M)"
          f"   {pct:.0%} of users touched")

# --------------------------------------------------- 2. Effect sizes from history
hdr("2. Effect size: naive observational vs holdout experiments in past launches")
g = past.groupby("family").agg(n=("feature", "count"), naive=("naive_effect", "mean"),
                               holdout=("holdout_effect", "mean"), holdout_sd=("holdout_effect", "std"),
                               retained=("effect_decay_after_30d", "mean"))
g["naive / holdout"] = g.naive / g.holdout
print(g.round(3).to_string())
print("\n  => Adopter-vs-non-adopter comparisons overstate impact (selection bias: people who")
print("     adopt a wishlist were already high-intent). Only HOLDOUT effects are used for sizing.")

naive_val = boot["D"][:, 0].mean() * g.loc["save_for_later", "naive"] * boot["D"][:, 1].mean() * CONTRIB_MARGIN
true_val = boot["D"][:, 0].mean() * g.loc["save_for_later", "holdout"] * boot["D"][:, 1].mean() * CONTRIB_MARGIN
print(f"\n  Wishlist annual value if sized on NAIVE adopter data: ${naive_val:,.0f}")
print(f"  Wishlist annual value sized on HOLDOUT experiments : ${true_val:,.0f}   ({naive_val/true_val:.0f}x smaller)")

# ------------------------------------------------- 3. Monte Carlo value model
hdr("3. Monte Carlo value model (all inputs are distributions, not point estimates)")
disc_factor = sum(1 / (1 + DISC) ** t for t in range(1, YEARS + 1))
maint_factor = disc_factor
results, inputs = {}, {}
for r in cand.itertuples():
    h = past[past.family == r.family]
    n, m, s = len(h), h.holdout_effect.mean(), h.holdout_effect.std()
    # predictive dist. for the NEXT launch: t with n-1 df, scale s*sqrt(1+1/n), truncated at 0
    eff = np.clip(m + stats.t.rvs(n - 1, size=SIMS, random_state=rng) * s * np.sqrt(1 + 1 / n), 0, None)
    ret = rng.uniform(h.effect_decay_after_30d.min(), h.effect_decay_after_30d.max(), SIMS)  # novelty haircut
    b = boot[r.project][rng.integers(0, B, SIMS)]
    units, aov = b[:, 0], b[:, 1]
    unit_value = (rng.uniform(*TICKET_COST, SIMS) if r.value_per_unit == "ticket_cost" else aov * CONTRIB_MARGIN)
    ok = rng.random(SIMS) > EXEC_RISK
    annual = units * eff * ret * unit_value * ok
    cost = r.eng_weeks * ENG_WEEK_COST
    npv = annual * disc_factor - cost - cost * MAINT * maint_factor
    results[r.project] = dict(npv=npv, annual=annual, cost=cost)
    inputs[r.project] = pd.DataFrame({"reach": units, "effect": eff, "retention": ret, "unit_value": unit_value})

tab = []
for r in cand.itertuples():
    x = results[r.project]
    tab.append({"project": r.project, "name": r.name, "eng_weeks": r.eng_weeks,
                "annual_value_P50": np.median(x["annual"]),
                "NPV_P10": np.percentile(x["npv"], 10), "NPV_P50": np.median(x["npv"]),
                "NPV_P90": np.percentile(x["npv"], 90), "E[NPV]": x["npv"].mean(),
                "P(NPV>0)": (x["npv"] > 0).mean(), "E[NPV]/eng_wk": x["npv"].mean() / r.eng_weeks})
T = pd.DataFrame(tab).set_index("project")
pd.options.display.float_format = lambda v: f"{v:,.2f}" if abs(v) < 10 else f"{v:,.0f}"
print(T.sort_values("E[NPV]/eng_wk", ascending=False).drop(columns="name").to_string())

# ------------------------------------------------------ 4. What drives uncertainty?
hdr("4. Sensitivity: which assumption matters most? (Spearman corr with NPV)")
for p in cand.project:
    c = inputs[p].apply(lambda col: 0.0 if col.nunique() == 1 else stats.spearmanr(col, results[p]["npv"])[0])
    print(f"  {p}: " + "  ".join(f"{k}={v:+.2f}" for k, v in c.items()))
print("  => Effect size dominates everywhere; reach is well pinned down from first-party data.")
print("     The best use of extra effort is a better effect estimate (MVP holdout), not more data pulls.")

# ------------------------------------------------------ 5. Portfolio under capacity
hdr(f"5. Portfolio choice under {CAPACITY} engineer-weeks of capacity")
best = None
for k in range(1, len(cand) + 1):
    for combo in itertools.combinations(cand.project, k):
        wk = cand.set_index("project").loc[list(combo)].eng_weeks.sum()
        if wk > CAPACITY: continue
        ev = sum(results[p]["npv"].mean() for p in combo)
        print(f"  {'+'.join(combo):<8} {wk:>3} wks  E[NPV]=${ev:>12,.0f}")
        if best is None or ev > best[1]: best = (combo, ev, wk)
print(f"\n  BEST: build {' + '.join(best[0])} ({best[2]} eng-weeks), E[NPV] ~ ${best[1]:,.0f}")

# ------------------------------------------------------------ plot
fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot([results[p]["npv"] / 1e6 for p in cand.project], tick_labels=[f"{p}\n{n[:22]}" for p, n in zip(cand.project, cand.name)],
           whis=(10, 90), showfliers=False)
ax.axhline(0, c="red", lw=.8); ax.set_ylabel("3-yr NPV ($M)")
ax.set_title("Uncertainty in project value (box=IQR, whiskers=P10-P90)")
fig.tight_layout(); fig.savefig(FIG / "npv_ranges.png", dpi=130); plt.close(fig)

hdr("6. Recommendation")
print("""  Rank by expected NPV per engineer-week AND by downside risk (P10, P(NPV>0)), not by raw size.
  Quantify the naive-vs-holdout gap for the 'obvious' PM favourite (wishlist) as the main
  reason it should be deprioritised, and propose a cheap validation (fake-door test /
  holdout on a lightweight MVP) before committing 60 engineer-weeks to it.""")
