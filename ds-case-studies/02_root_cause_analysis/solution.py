"""Case 2 solution: Root cause analysis of a sudden drop in orders / conversion."""
import numpy as np, pandas as pd, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data/funnel_daily.csv", parse_dates=["date"])
log = pd.read_csv(HERE / "data/release_log.csv", parse_dates=["date"])
start = df.date.min()
df["day"] = (df.date - start).dt.days
PRE, POST = range(56, 70), range(76, 90)       # two aligned 14-day windows (same weekday mix)
def hdr(t): print(f"\n{'='*70}\n{t}\n{'='*70}")
def conv(g): return g.orders.sum() / g.sessions.sum()

# ------------------------------------------------ 1. Size & shape of the drop
hdr("1. Confirm the drop is real and size it (day-of-week adjusted)")
d = df.groupby("day")[["sessions", "orders"]].sum(); d["cvr"] = d.orders / d.sessions
pre, post = d.loc[PRE], d.loc[POST]
print(f"  Sessions/day : {pre.sessions.mean():8.0f} -> {post.sessions.mean():8.0f} ({post.sessions.mean()/pre.sessions.mean()-1:+.1%})")
print(f"  Orders/day   : {pre.orders.mean():8.0f} -> {post.orders.mean():8.0f} ({post.orders.mean()/pre.orders.mean()-1:+.1%})")
print(f"  Conversion   : {pre.orders.sum()/pre.sessions.sum():.3%} -> {post.orders.sum()/post.sessions.sum():.3%}")
print("  Note: windows are 2 full weeks each so the weekend dip cancels out; a naive")
print("  'today vs yesterday' comparison would have blamed the weekend.")
fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
ax[0].plot(d.index, d.orders); ax[0].set_ylabel("Orders/day")
ax[1].plot(d.index, d.cvr * 100, c="C1"); ax[1].set_ylabel("Conversion (%)"); ax[1].set_xlabel("Day")
for _, r in log.iterrows():
    for a in ax: a.axvline((r.date - start).days, ls="--", c="grey", lw=.7)
    ax[0].text((r.date - start).days, ax[0].get_ylim()[1], r.event[:22], rotation=90, va="top", fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "orders_and_conversion.png", dpi=130); plt.close(fig)

# ------------------------------------------------ 2. Funnel: which step broke?
hdr("2. Where in the funnel? (step conversion rates, pre vs post)")
steps = ["sessions", "product_views", "add_to_cart", "checkout_start", "orders"]
f_pre = df[df.day.isin(PRE)][steps].sum(); f_post = df[df.day.isin(POST)][steps].sum()
for a, b in zip(steps[:-1], steps[1:]):
    r0, r1 = f_pre[b] / f_pre[a], f_post[b] / f_post[a]
    flag = "  <-- BROKEN" if r1 / r0 < .95 else ""
    print(f"  {a:>15} -> {b:<15} {r0:6.1%} -> {r1:6.1%} ({r1/r0-1:+6.1%}){flag}")
print("  => Traffic and upper funnel are fine: this is a payment/checkout-completion problem,")
print("     not a demand, acquisition or tracking problem.")

# ------------------------------------------- 3. Expected-vs-actual counterfactual
hdr("3. Which segments contributed? Expected (pre-period rates) vs actual orders")
# Baseline conversion by (platform, country, channel) from the PRE window, applied to POST sessions.
# This holds traffic mix fixed, so it isolates RATE problems, and it works for segments (like
# app 5.2) that did not exist in the pre-period.
base = df[df.day.isin(PRE)].groupby(["platform", "country", "channel"])[["sessions", "orders"]].sum()
base_cvr = (base.orders / base.sessions).rename("base_cvr")
post_df = df[df.day.isin(POST)].join(base_cvr, on=["platform", "country", "channel"])
post_df["expected"] = post_df.sessions * post_df.base_cvr
post_df["gap"] = post_df.expected - post_df.orders           # >0 means we lost orders
total_gap = post_df.gap.sum()
print(f"  Expected orders (post window): {post_df.expected.sum():,.0f}   Actual: {post_df.orders.sum():,.0f}"
      f"   Gap: {total_gap:,.0f} ({total_gap/post_df.expected.sum():.1%})\n")
def contribution(dim):
    g = post_df.groupby(dim).agg(sessions=("sessions", "sum"), expected=("expected", "sum"),
                                 actual=("orders", "sum"), gap=("gap", "sum"))
    g["cvr_vs_expected"] = g.actual / g.expected - 1
    g["share_of_gap"] = g.gap / total_gap
    return g.sort_values("gap", ascending=False)
for dim in ["platform", "country", "channel", "app_version"]:
    print(f"  By {dim}:")
    print(contribution(dim)[["cvr_vs_expected", "share_of_gap"]].to_string(float_format=lambda v: f"{v:+.1%}"), "\n")
print("  => android, BR/DE and app 5.2 each absorb ~all of the gap on their own, yet android users in")
print("     US/UK are fine, so no single dimension is the cause: an INTERACTION. Drill into combinations.")

# ------------------------------------------- 4. Interaction drill-down
hdr("4. Drill into the interaction: platform x app_version x country")
x = post_df.groupby(["platform", "app_version", "country"]).agg(
    expected=("expected", "sum"), actual=("orders", "sum"), gap=("gap", "sum"))
x["vs_expected"] = x.actual / x.expected - 1
x["share_of_gap"] = x.gap / total_gap
print(x.sort_values("gap", ascending=False).head(6).to_string(float_format=lambda v: f"{v:,.3f}"))
bug_share = x.loc[[("android", "5.2", "BR"), ("android", "5.2", "DE")]].gap.sum() / total_gap
print(f"\n  Android 5.2 in BR+DE explains {bug_share:.0%} of the order gap")
print("  (>100% because a few healthy segments slightly beat their baseline, which nets out.)")

# ------------------------------------------- 5. Counterfactual / DiD-style checks
hdr("5. Causal check: same market + same OS, new vs old app version, same days")
p = df[df.day.isin(POST) & (df.platform == "android")].copy()
p["mkt"] = np.where(p.country.isin(["BR", "DE"]), "BR/DE", "US/UK")
tab = p.groupby(["mkt", "app_version"]).apply(conv, include_groups=False).unstack()
tab["5.2 vs 5.1"] = tab["5.2"] / tab["5.1"] - 1
print(tab.to_string(float_format=lambda v: f"{v:.3f}"))
did = (tab.loc["BR/DE", "5.2"] / tab.loc["BR/DE", "5.1"]) / (tab.loc["US/UK", "5.2"] / tab.loc["US/UK", "5.1"]) - 1
print(f"\n  Difference-in-differences (ratio of ratios): {did:+.1%}")
print("  5.2 is harmless in US/UK and broken in BR/DE; old 5.1 users in BR/DE are fine.")
print("  => the version AND the market are both necessary: a payment-method regression.")

# ------------------------------------------- 6. Dose-response during rollout
hdr("6. Dose-response: loss should scale with 5.2 rollout share")
android_br_de = df[(df.platform == "android") & df.country.isin(["BR", "DE"])]
dr = android_br_de[android_br_de.day >= 66].groupby("day").apply(
    lambda g: pd.Series({"share_5.2": g[g.app_version == "5.2"].sessions.sum() / g.sessions.sum(),
                         "cvr": g.orders.sum() / g.sessions.sum()}), include_groups=False)
print(dr.head(12).round(4).to_string())
print(f"  corr(share of 5.2, conversion) = {dr['share_5.2'].corr(dr.cvr):.2f}")

# ------------------------------------------- 7. Mix-shift red herring
hdr("7. Red herring check: channel mix-shift (paid social +35%)")
a = df[df.day.isin(PRE)].groupby("channel")[["sessions", "orders"]].sum()
b = df[df.day.isin(POST)].groupby("channel")[["sessions", "orders"]].sum()
w0, w1 = a.sessions / a.sessions.sum(), b.sessions / b.sessions.sum()
r0, r1 = a.orders / a.sessions, b.orders / b.sessions
mix = ((w1 - w0) * r0).sum();  rate = (w1 * (r1 - r0)).sum()
print(f"  Total conversion change : {(b.orders.sum()/b.sessions.sum()) - (a.orders.sum()/a.sessions.sum()):+.4%} pts")
print(f"    from channel MIX shift: {mix:+.4%} pts   ({mix/(mix+rate):.0%})")
print(f"    from within-channel RATE: {rate:+.4%} pts   ({rate/(mix+rate):.0%})")
print("  => Paid social shifted the mix a bit (a real but minor drag); the rate drop dominates.")

# ------------------------------------------- 8. Impact + recommendation
hdr("8. Business impact & recommendation")
print(f"  Estimated orders lost per day at current rollout: ~{total_gap/len(POST):,.0f} "
      f"({total_gap/post_df.expected.sum():.1%} of expected)")
print("""
  ROOT CAUSE: Android v5.2 introduced a payment-completion regression for local payment
  methods in BR/DE (checkout_start -> order). Timing, funnel step, segment interaction,
  version-vs-version DiD and dose-response with rollout share all agree.
  ACTIONS: halt the staged rollout of 5.2 (kill-switch), hotfix, add alerting on step-level
  conversion by (platform, version, country), write a post-mortem.
  RULED OUT: seasonality (weekday-aligned windows), traffic/acquisition (sessions up ~3%, driven by paid social),
  tracking breakage (upper funnel normal), UK organic decay and paid-social mix shift (minor).""")
