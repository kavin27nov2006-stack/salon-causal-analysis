# %% [markdown]
# # Salon Experiment & Causal Analysis
# **Glow Salon & Spa chain, Coimbatore - 22 outlets, ~305,000 rows**
#
# This notebook covers the whole brief:
#
# | Part | Question | Method |
# |---|---|---|
# | 1 | Can we trust the data? | cleaning: no-shows hidden as cancellations, service-name chaos, walk-ins without IDs |
# | 2 | How should the next initiative be tested? | hypothesis, metrics, guardrails, power analysis, duration |
# | 3 | Did the WhatsApp reminder A/B test work? | balance, sample-ratio mismatch, t-test + bootstrap CIs |
# | 4 | Could the test have been shorter? | CUPED and regression adjustment |
# | 5 | Did last quarter's loyalty programme *really* help? | difference-in-differences vs. Tiruppur-Erode control region, parallel-trends checks |
# | 6 | Who gained / lost? | segmented DiD, Holm-corrected |
# | 7 | What do we recommend, and what could make us wrong? | decision rules + threats to validity |
#
# **A note on ground truth.** The data are synthetic, so `ground_truth/` holds the *true* effects. They are used **only** to
# validate the cleaning and to show whether the estimators recover the truth. Every estimate below is computed from the
# observable data alone, exactly as it would be in a real engagement.

# %%
import json, re, warnings, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportion_confint
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebook" else os.getcwd()
DATA, TRUTH, FIG = (os.path.join(ROOT, d) for d in ("data", "ground_truth", "figures"))
os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(2025)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 9})
C_T, C_C, C_G = "#1f5fa8", "#d9822b", "#6b7280"   # treated, control, neutral
R = {}                                             # all headline numbers -> results.json
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)

START = pd.Timestamp("2025-01-06"); LAUNCH_WEEK = 39; N_WEEKS = 51
outlets = pd.read_csv(f"{DATA}/outlets.csv")
stylists = pd.read_csv(f"{DATA}/stylists.csv")
appt = pd.read_csv(f"{DATA}/appointments.csv", parse_dates=["appt_start"])
prod = pd.read_csv(f"{DATA}/product_sales.csv", parse_dates=["sale_date"])
exp = pd.read_csv(f"{DATA}/experiment_clients.csv")
truth_a = pd.read_csv(f"{TRUTH}/appointments_truth.csv")
truth = json.load(open(f"{TRUTH}/truth.json"))
print({k: len(v) for k, v in dict(outlets=outlets, stylists=stylists, appointments=appt, product_sales=prod, experiment=exp).items()})
print("appointment + product rows:", len(appt) + len(prod))

def pct(b, lo=None, hi=None):
    """log-point coefficient (+ CI) -> percent change"""
    f = lambda x: 100 * (np.exp(x) - 1)
    return (f(b),) if lo is None else (f(b), f(lo), f(hi))

# %% [markdown]
# ## Part 1 - Data audit and cleaning
# Three traps were named in the brief. Each is checked and fixed here.

# %%
audit = pd.DataFrame({
    "rows": [len(appt)],
    "outlets": [appt.outlet_id.nunique()],
    "date range": [f"{appt.appt_start.min():%Y-%m-%d} -> {appt.appt_start.max():%Y-%m-%d}"],
    "status = cancelled": [f"{(appt.status == 'cancelled').mean():.1%}"],
    "client_id missing": [f"{appt.client_id.isna().mean():.1%}"],
    "distinct raw service names": [appt.service_name_raw.nunique()],
})
display(audit.T.rename(columns={0: "value"}))

# %% [markdown]
# ### 1a. No-shows recorded as cancellations
# The system has one status, `cancelled`. A no-show never calls: the till auto-closes the booking *after* the slot start
# (`cancelled_offset_min > 0`). A genuine cancellation happens *before* the slot. Rule: **cancelled and offset > -30 min -> no-show**
# (30 min grace because late phone calls are messy).

# %%
appt["status_clean"] = np.where(appt.status == "completed", "completed",
                         np.where(appt.cancelled_offset_min > -30, "no_show", "cancelled"))
appt = appt.merge(truth_a, on="appointment_id", how="left")      # truth used for validation only
cm = pd.crosstab(appt.true_status, appt.status_clean)
display(cm)
isc = appt.status == "cancelled"
tp = ((appt.status_clean == "no_show") & (appt.true_status == "no_show")).sum()
prec = tp / (appt.status_clean == "no_show").sum(); rec = tp / (appt.true_status == "no_show").sum()
share_raw = (appt.status == "cancelled").mean()
ns_true = (appt.true_status == "no_show").mean(); ns_clean = (appt.status_clean == "no_show").mean()
booked = appt[appt.status_clean != "cancelled"]
print(f"recovery precision={prec:.3f} recall={rec:.3f}")
print(f"'cancelled' as logged: {share_raw:.1%} | true no-show share of all rows {ns_true:.2%} | recovered {ns_clean:.2%}")
R["noshow_recovery_precision"], R["noshow_recovery_recall"] = float(prec), float(rec)
R["cancelled_share_raw"], R["noshow_share_clean"] = float(share_raw), float(ns_clean)

# %% [markdown]
# ### 1b. Service names that differ by outlet
# 50 spellings -> 10 canonical services via ordered keyword rules (order matters: "Body *Spa* Massage" must hit *massage* before *spa*).

# %%
RULES = [("bridal|bride|wedding", "Bridal Package"), ("wax", "Waxing"), ("massage", "Body Massage"),
         ("mani|pedi", "Mani-Pedi"), ("keratin|smooth", "Keratin Treatment"), ("colou?r", "Hair Colour"),
         ("hair ?spa|spa - hair", "Hair Spa"), ("clean", "Cleanup"), ("facial", "Facial"), (r"cut|^hc", "Haircut")]
def canon_service(s):
    t = s.lower().strip()
    for pat, name in RULES:
        if re.search(pat, t): return name
    return "UNMAPPED"
uniq = pd.Series(appt.service_name_raw.unique())
mapping = {s: canon_service(s) for s in uniq}
appt["service"] = appt.service_name_raw.map(mapping)
print("distinct raw names:", len(uniq), "| unmapped:", (appt.service == "UNMAPPED").sum())
acc = (appt.service == appt.true_service).mean()
print(f"mapping accuracy vs truth: {acc:.4%}")
R["service_raw_names"], R["service_map_accuracy"] = int(len(uniq)), float(acc)
CATEGORY = {"Haircut": "Hair", "Hair Colour": "Hair", "Hair Spa": "Hair", "Keratin Treatment": "Hair", "Facial": "Skin",
            "Cleanup": "Skin", "Mani-Pedi": "Spa & Nails", "Body Massage": "Spa & Nails", "Waxing": "Grooming", "Bridal Package": "Bridal"}
appt["category"] = appt.service.map(CATEGORY)
display(pd.DataFrame({"raw spellings": appt.groupby("service").service_name_raw.nunique(),
                      "rows": appt.service.value_counts()}).sort_values("rows", ascending=False))

# %% [markdown]
# ### 1c. Walk-ins without client IDs
# 18% of rows. Policy: **keep them in revenue and volume metrics** (they are real money), **drop them from any
# per-client metric** (retention, repeat rate). Walk-ins also cannot earn loyalty points - this matters in Part 5.

# %%
appt["identified"] = appt.client_id.notna()
appt["client_status"] = np.where(appt.identified, "identified", "walk-in")
print(pd.crosstab(appt.booking_channel, appt.client_status))
appt = appt.merge(stylists[["stylist_id", "seniority"]], on="stylist_id", how="left")
appt = appt.merge(outlets[["outlet_id", "region", "tier", "loyalty_program"]], on="outlet_id", how="left")
appt["week"] = (appt.appt_start.dt.normalize() - START).dt.days // 7
appt["treated_outlet"] = (appt.loyalty_program == "Y").astype(int)
prod_att = prod.dropna(subset=["appointment_id"]).groupby("appointment_id").amount.sum().rename("product_amount")
appt = appt.merge(prod_att, on="appointment_id", how="left"); appt["product_amount"] = appt.product_amount.fillna(0)
comp = appt[appt.status_clean == "completed"].copy()
# list-price benchmark: chain-wide mean price of each service BEFORE launch. Used later to strip random service-mix noise from DiD.
list_price = comp[comp.week < LAUNCH_WEEK].groupby("service").amount_paid.mean()
comp["list_price"] = comp.service.map(list_price)
print("completed visits:", len(comp), "| outlet-weeks:", comp.groupby(["outlet_id", "week"]).ngroups)

# %% [markdown]
# ## Part 2 - Experiment design: WhatsApp rebooking reminder
# **Initiative.** Send a personalised WhatsApp message 3 days after a visit with a one-tap rebooking link.
#
# **Hypothesis.**  H0: 60-day rebooking rate is the same with and without the reminder.  H1: it is different (two-sided, alpha = 0.05).
#
# **Primary metric - 60-day client retention** = share of enrolled identified clients with >= 1 *completed* visit within
# 60 days of the enrolment visit. Chosen over the other two candidates because (i) the reminder acts on the rebooking decision directly,
# (ii) revenue per visit is only observed for clients who return - conditioning on a post-treatment outcome - and (iii) no-show
# rate is a *rate over bookings* whose denominator the treatment itself changes. Those two become guardrails.
#
# **Guardrails (non-inferiority):** no-show rate (upper CI bound of increase < +1.0 pp), revenue per completed visit (lower CI bound > -5%),
# WhatsApp opt-out rate (< 3% of messaged clients).

# %%
BASE_P = 0.35          # design-stage assumption (CRM history for 60-day rebooking); verified post-hoc against control arm
MDE = 0.025            # smallest lift worth the WhatsApp cost: +2.5 pp absolute
ALPHA, POWER = 0.05, 0.80

def n_per_arm(p0, mde, alpha=.05, power=.8):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    p1 = p0 + mde
    return z**2 * (p0 * (1 - p0) + p1 * (1 - p1)) / mde**2
n_closed = n_per_arm(BASE_P, MDE)
n_sm = NormalIndPower().solve_power(effect_size=proportion_effectsize(BASE_P + MDE, BASE_P), alpha=ALPHA, power=POWER, ratio=1)
BUFFER = 0.10          # unreachable clients (no WhatsApp) + export failures
n_plan = int(np.ceil(n_closed * (1 + BUFFER) / 500) * 500)
print(f"closed form: {n_closed:,.0f}/arm | statsmodels (Cohen h): {n_sm:,.0f}/arm | with 10% buffer, rounded: {n_plan:,}/arm")

grid = pd.DataFrame([{"MDE (pp)": m * 100, "power": pw, "n per arm": int(np.ceil(n_per_arm(BASE_P, m, power=pw))),
                      "total": 2 * int(np.ceil(n_per_arm(BASE_P, m, power=pw)))} for m in (.015, .02, .025, .03, .04) for pw in (.8, .9)])
display(grid)

# enrolment capacity from real traffic: unique identified clients with a completed visit per week (pre-launch weeks)
elig = comp[comp.identified & (comp.week < LAUNCH_WEEK)].groupby("week").client_id.nunique()
weekly_elig = float(elig.mean())
ROLLOUT = 0.5          # reminder is switched on for half of all eligible traffic (template + staffing limits)
enrol_per_week = weekly_elig * ROLLOUT
enrol_weeks = int(np.ceil(2 * n_plan / enrol_per_week))
MATURE_DAYS = 60
total_days = enrol_weeks * 7 + MATURE_DAYS
print(f"eligible clients/week = {weekly_elig:,.0f}; enrolment capacity = {enrol_per_week:,.0f}/week")
print(f"enrolment {enrol_weeks} weeks + {MATURE_DAYS}-day maturation = {total_days} days (~{total_days/7:.1f} weeks)")
R.update(dict(design_baseline=BASE_P, design_mde_pp=MDE * 100, design_alpha=ALPHA, design_power=POWER,
              design_n_closed=float(n_closed), design_n_per_arm=int(n_plan), design_weekly_eligible=weekly_elig,
              design_enrol_per_week=float(enrol_per_week), design_enrol_weeks=enrol_weeks, design_total_days=int(total_days)))

# power curve figure
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for m, col in zip((.02, .025, .03), (C_G, C_T, C_C)):
    ns = np.arange(500, 12001, 250)
    pw = [NormalIndPower().power(proportion_effectsize(BASE_P + m, BASE_P), nobs1=n, alpha=ALPHA) for n in ns]
    ax.plot(ns, pw, color=col, label=f"MDE {m*100:.1f} pp")
ax.axhline(.8, ls="--", color="k", lw=.8); ax.axvline(n_plan, ls=":", color=C_T)
ax.set_xlabel("clients per arm"); ax.set_ylabel("power"); ax.legend(frameon=False); ax.set_title("Power curve (baseline 35%)")
fig.tight_layout(); fig.savefig(f"{FIG}/power_curve.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## Part 3 - Analysing the experiment data
# 13,445 clients exported from the experiment platform. Intended split 50/50.

# %% [markdown]
# ### 3a. Sample-ratio mismatch (SRM) - checked *before* looking at any outcome

# %%
cnt = exp.variant.value_counts()
chi2 = stats.chisquare([cnt["control"], cnt["treatment"]])
print(cnt.to_dict(), f"| treatment share {cnt['treatment']/cnt.sum():.3%} | chi2={chi2.statistic:.2f}, p={chi2.pvalue:.2e}")
R["srm_full"] = dict(control=int(cnt["control"]), treatment=int(cnt["treatment"]), chi2=float(chi2.statistic), p=float(chi2.pvalue))

# diagnose: which clients are missing?
wa = exp.groupby("variant").has_whatsapp.apply(lambda s: (s == 0).mean()).rename("share with NO whatsapp")
display(wa.to_frame().T)
reach = exp[exp.has_whatsapp == 1].copy()
cnt2 = reach.variant.value_counts()
chi2b = stats.chisquare([cnt2["control"], cnt2["treatment"]])
print(f"reachable-only: {cnt2.to_dict()} chi2={chi2b.statistic:.3f}, p={chi2b.pvalue:.3f}")
R["srm_reachable"] = dict(control=int(cnt2["control"]), treatment=int(cnt2["treatment"]), chi2=float(chi2b.statistic), p=float(chi2b.pvalue))
R["whatsapp_missing_share"] = {k: float(v) for k, v in wa.items()}

# %% [markdown]
# **Diagnosis.** The treatment arm is short of ~550 clients and *all* the missing ones are clients without a WhatsApp number: the export
# job dropped them in the treatment arm only (control kept them). Because "reachable on WhatsApp" is a pre-treatment attribute, the
# subgroup `has_whatsapp = 1` was never touched by the bug - randomisation is intact inside it (SRM passes there). **Analysis population:
# reachable clients, both arms.** The full-sample estimate is reported as a sensitivity check.
# The dropped clients are less engaged (low visit frequency), so the full sample is also confounded.

# %% [markdown]
# ### 3b. Randomisation balance (standardised mean differences)

# %%
def smd(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
def balance(df):
    t, c = df[df.variant == "treatment"], df[df.variant == "control"]
    rows = []
    for col in ["pre_spend_90d", "pre_visits_90d", "tenure_days", "enroll_week", "has_whatsapp"]:
        rows.append((col, c[col].mean(), t[col].mean(), smd(t[col], c[col]), stats.ttest_ind(t[col], c[col], equal_var=False).pvalue))
    for col, lvl in [("client_type", "new"), ("gender", "F"), ("outlet_tier", "premium")]:
        a, b = (t[col] == lvl).astype(float), (c[col] == lvl).astype(float)
        p = stats.chi2_contingency(pd.crosstab(df.variant, df[col] == lvl))[1]
        rows.append((f"share {col}={lvl}", b.mean(), a.mean(), smd(a, b), p))
    out = pd.DataFrame(rows, columns=["covariate", "control", "treatment", "SMD", "p"]).set_index("covariate")
    out["flag |SMD|>0.1"] = out.SMD.abs() > 0.1
    return out
bal_full, bal_reach = balance(exp), balance(reach)
print("FULL export:"); display(bal_full.round(3))
print("REACHABLE only:"); display(bal_reach.round(3))
R["balance_full"] = bal_full.round(4).reset_index().to_dict("records")
R["balance_reach"] = bal_reach.round(4).reset_index().to_dict("records")
# joint test: can covariates predict assignment?  (F-test of a logit/LPM)
for name, d in (("full", exp), ("reachable", reach)):
    m = smf.ols("is_t ~ pre_spend_90d + pre_visits_90d + tenure_days + C(client_type) + C(gender) + C(outlet_tier) + enroll_week", d.assign(is_t=(d.variant == "treatment").astype(int))).fit()
    print(f"joint covariate->assignment F-test ({name}): F={m.fvalue:.2f}, p={m.f_pvalue:.3f}")
    R[f"joint_balance_p_{name}"] = float(m.f_pvalue)

# %% [markdown]
# ### 3c. Primary metric - 60-day retention (with confidence intervals)

# %%
def boot_ci(fn, t, c, B=2000, alpha=.05):
    out = np.empty(B); nt, nc = len(t), len(c)
    for b in range(B):
        out[b] = fn(t.iloc[rng.integers(0, nt, nt)], c.iloc[rng.integers(0, nc, nc)])
    return np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])

def prop_test(df, y="retained_60d"):
    t, c = df[df.variant == "treatment"][y], df[df.variant == "control"][y]
    d = t.mean() - c.mean()
    se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    z = stats.norm.ppf(.975)
    tt = stats.ttest_ind(t, c, equal_var=False)
    bl, bh = boot_ci(lambda a, b: a.mean() - b.mean(), t, c)
    return dict(control=c.mean(), treatment=t.mean(), diff_pp=100 * d, ci_lo_pp=100 * (d - z * se), ci_hi_pp=100 * (d + z * se),
                boot_lo_pp=100 * bl, boot_hi_pp=100 * bh, rel_lift_pct=100 * d / c.mean(), p_welch=tt.pvalue, n_t=len(t), n_c=len(c))
ret_reach, ret_full = prop_test(reach), prop_test(exp)
display(pd.DataFrame({"reachable (primary)": ret_reach, "full export (sensitivity)": ret_full}).T.round(4))
R["ab_retention_reach"], R["ab_retention_full"] = {k: float(v) for k, v in ret_reach.items()}, {k: float(v) for k, v in ret_full.items()}
print(f"TRUTH (synthetic): true retention effect among reachable = {truth['ab_true_retention_effect_among_reachable_pp']:.2f} pp")

# %% [markdown]
# ### 3d. Guardrails and secondary metrics

# %%
t, c = reach[reach.variant == "treatment"], reach[reach.variant == "control"]
# no-show rate: pooled ratio over bookings, client-level bootstrap
ns = lambda d: d.post_noshows_60d.sum() / d.post_bookings_60d.sum()
d_ns = ns(t) - ns(c); lo, hi = boot_ci(lambda a, b: ns(a) - ns(b), t, c)
# revenue per completed visit among returners (conditional metric - guardrail only)
rpv = lambda d: d.post_revenue_60d.sum() / d.post_visits_60d.sum()
d_rpv = rpv(t) / rpv(c) - 1; rlo, rhi = boot_ci(lambda a, b: rpv(a) / rpv(b) - 1, t, c)
# revenue per client (unconditional, zeros included)
d_rev = t.post_revenue_60d.mean() - c.post_revenue_60d.mean()
tw = stats.ttest_ind(t.post_revenue_60d, c.post_revenue_60d, equal_var=False)
se_rev = np.sqrt(t.post_revenue_60d.var(ddof=1) / len(t) + c.post_revenue_60d.var(ddof=1) / len(c))
vlo, vhi = boot_ci(lambda a, b: a.post_revenue_60d.mean() - b.post_revenue_60d.mean(), t, c)
# opt-out (treatment only), Wilson CI
oo = t.whatsapp_opt_out.sum(); oo_lo, oo_hi = proportion_confint(oo, len(t), method="wilson")
guard = pd.DataFrame([
    ["No-show rate (pp), T - C", ns(c) * 100, ns(t) * 100, d_ns * 100, lo * 100, hi * 100, "upper < +1.0 pp", hi * 100 < 1.0],
    ["Revenue / completed visit, returners (%)", rpv(c), rpv(t), d_rpv * 100, rlo * 100, rhi * 100, "lower > -5%", rlo * 100 > -5],
    ["WhatsApp opt-out rate (%)", np.nan, 100 * oo / len(t), np.nan, 100 * oo_lo, 100 * oo_hi, "upper < 3%", oo_hi * 100 < 3],
], columns=["metric", "control", "treatment", "effect", "CI lo", "CI hi", "rule", "PASS"])
display(guard.round(3))
sec = pd.DataFrame([["Revenue per client, 60d (Rs)", c.post_revenue_60d.mean(), t.post_revenue_60d.mean(), d_rev, d_rev - 1.96 * se_rev, d_rev + 1.96 * se_rev, tw.pvalue, vlo, vhi]],
                   columns=["metric", "control", "treatment", "effect", "CI lo (t)", "CI hi (t)", "p (Welch)", "boot lo", "boot hi"])
display(sec.round(3))
R["guardrails"] = guard.round(4).to_dict("records"); R["ab_revenue_per_client"] = sec.round(4).to_dict("records")[0]

# %% [markdown]
# ### 3e. Which clients respond? (A/B heterogeneity - exploratory)

# %%
het = []
for col in ["client_type", "gender", "outlet_tier"]:
    for lvl, d in reach.groupby(col):
        r = prop_test(d); het.append([col, lvl, r["n_t"] + r["n_c"], r["diff_pp"], r["ci_lo_pp"], r["ci_hi_pp"]])
het = pd.DataFrame(het, columns=["split", "level", "n", "effect (pp)", "CI lo", "CI hi"])
display(het.round(2)); R["ab_heterogeneity"] = het.round(3).to_dict("records")
inter = smf.ols("retained_60d ~ I(variant=='treatment') * C(client_type)", reach).fit(cov_type="HC3")
print(inter.summary().tables[1])
R["ab_interaction_new_p"] = float(inter.pvalues.iloc[-1])

# %% [markdown]
# ## Part 4 (stretch) - CUPED and regression adjustment
# Idea: each client's pre-experiment spend `X` predicts post-experiment revenue `Y`. Subtract the predictable part:
# `Y* = Y - theta (X - mean X)`, `theta = Cov(Y,X)/Var(X)`. The estimate stays unbiased (X is pre-treatment) but variance shrinks by `rho^2`.

# %%
Y, X = reach.post_revenue_60d, reach.pre_spend_90d
rho = np.corrcoef(Y, X)[0, 1]; theta = np.cov(Y, X)[0, 1] / X.var()
reach["rev_cuped"] = Y - theta * (X - X.mean())
vr = 1 - reach.rev_cuped.var() / Y.var()
def diff_se(col, d=reach):
    a, b = d[d.variant == "treatment"][col], d[d.variant == "control"][col]
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
d0, s0 = diff_se("post_revenue_60d"); d1, s1 = diff_se("rev_cuped")
ols_raw = smf.ols("post_revenue_60d ~ I(variant=='treatment')", reach).fit(cov_type="HC3")
ols_adj = smf.ols("post_revenue_60d ~ I(variant=='treatment') + pre_spend_90d + pre_visits_90d + C(client_type) + C(gender) + C(outlet_tier)", reach).fit(cov_type="HC3")
ret_raw = smf.ols("retained_60d ~ I(variant=='treatment')", reach).fit(cov_type="HC3")
ret_adj = smf.ols("retained_60d ~ I(variant=='treatment') + pre_spend_90d + pre_visits_90d + C(client_type) + C(gender) + C(outlet_tier)", reach).fit(cov_type="HC3")
k = "I(variant == 'treatment')[T.True]"
cup = pd.DataFrame([
    ["Revenue/client - raw", d0, s0, d0 - 1.96 * s0, d0 + 1.96 * s0, 1.0],
    ["Revenue/client - CUPED (pre_spend)", d1, s1, d1 - 1.96 * s1, d1 + 1.96 * s1, (s1 / s0) ** 2],
    ["Revenue/client - regression adj.", ols_adj.params[k], ols_adj.bse[k], *ols_adj.conf_int().loc[k], (ols_adj.bse[k] / ols_raw.bse[k]) ** 2],
    ["Retention (pp) - raw", 100 * ret_raw.params[k], 100 * ret_raw.bse[k], *(100 * ret_raw.conf_int().loc[k]), 1.0],
    ["Retention (pp) - regression adj.", 100 * ret_adj.params[k], 100 * ret_adj.bse[k], *(100 * ret_adj.conf_int().loc[k]), (ret_adj.bse[k] / ret_raw.bse[k]) ** 2],
], columns=["estimator", "effect", "SE", "CI lo", "CI hi", "variance ratio vs raw"])
display(cup.round(3))
print(f"corr(pre_spend, post_revenue) = {rho:.3f}; theta = {theta:.3f}; variance reduction = {vr:.1%}")
vr_ret = 1 - (ret_adj.bse[k] / ret_raw.bse[k]) ** 2
R["cuped"] = dict(rho=float(rho), theta=float(theta), var_reduction=float(vr), table=cup.round(4).to_dict("records"),
                  var_reduction_retention_regadj=float(vr_ret))

# power-by-sample-size simulation. Resample (pre, post) pairs from the CONTROL arm only, add a known lift to the
# "treated" half, and count rejections. (Sub-sampling the two real arms would reuse the same realised effect and flatter both methods.)
LIFT = float(d0)                       # inject the observed revenue lift (Rs per client)
ctrl = reach[reach.variant == "control"][["pre_spend_90d", "post_revenue_60d"]].values
def sim_power(n, reps=500):
    rej_raw = rej_cup = 0
    for _ in range(reps):
        ia, ib = rng.integers(0, len(ctrl), n), rng.integers(0, len(ctrl), n)
        xa, ya = ctrl[ia, 0], ctrl[ia, 1] + LIFT; xb, yb = ctrl[ib, 0], ctrl[ib, 1]
        rej_raw += stats.ttest_ind(ya, yb, equal_var=False).pvalue < .05
        xx, yy = np.r_[xa, xb], np.r_[ya, yb]; th = np.cov(yy, xx)[0, 1] / xx.var(ddof=1)
        rej_cup += stats.ttest_ind(ya - th * (xa - xx.mean()), yb - th * (xb - xx.mean()), equal_var=False).pvalue < .05
    return rej_raw / reps, rej_cup / reps
ns_grid = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000]
curve = pd.DataFrame([(n, *sim_power(n)) for n in ns_grid], columns=["n per arm", "power raw", "power CUPED"])
display(curve.round(3))
def n_for_power(col, target=.8):
    ok = curve[curve[col] >= target]
    return int(ok["n per arm"].iloc[0]) if len(ok) else np.nan
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.plot(curve["n per arm"], curve["power raw"], "-o", color=C_G, label="raw difference"); ax.plot(curve["n per arm"], curve["power CUPED"], "-o", color=C_T, label="CUPED")
ax.axhline(.8, ls="--", color="k", lw=.8); ax.set_xlabel("clients per arm"); ax.set_ylabel("simulated power"); ax.legend(frameon=False)
ax.set_title("Revenue per client: power, raw vs CUPED"); fig.tight_layout(); fig.savefig(f"{FIG}/cuped_power.png", dpi=200); plt.close(fig)
shrink = vr  # n required scales with variance
dur_days_raw = total_days
enrol_days_raw = enrol_weeks * 7
enrol_days_cuped = enrol_days_raw * (1 - shrink)
print(f"required sample falls by ~{shrink:.0%} -> enrolment {enrol_days_raw:.0f} -> {enrol_days_cuped:.0f} days "
      f"(saves {enrol_days_raw-enrol_days_cuped:.0f} days; the 60-day maturation window cannot be shortened)")
R["cuped"].update(dict(sim_curve=curve.round(3).to_dict("records"), n80_raw=n_for_power("power raw"), n80_cuped=n_for_power("power CUPED"),
                       enrol_days_raw=int(enrol_days_raw), enrol_days_cuped=float(enrol_days_cuped), days_saved=float(enrol_days_raw - enrol_days_cuped),
                       total_days_cuped=float(enrol_days_cuped + MATURE_DAYS)))

# %% [markdown]
# ## Part 5 - Did last quarter's loyalty programme work? Difference-in-differences
# The loyalty programme went live **6 Oct 2025 (week 39)** at the 12 Coimbatore outlets. There was no experiment. The 10 Tiruppur-Erode outlets
# did not launch it and serve as the control region. Primary outcome: **service revenue per completed visit** (the quantity the
# programme is meant to lift), analysed in logs so effects read as percentages.

# %%
g = comp.groupby(["outlet_id", "week"]).agg(visits=("appointment_id", "size"), svc=("amount_paid", "sum"), prod=("product_amount", "sum"), expd=("list_price", "sum")).reset_index()
panel = g.merge(outlets[["outlet_id", "region", "tier", "loyalty_program"]], on="outlet_id")
panel["rpv"] = panel.svc / panel.visits; panel["rpv_total"] = (panel.svc + panel["prod"]) / panel.visits
panel["treated"] = (panel.loyalty_program == "Y").astype(int); panel["post"] = (panel.week >= LAUNCH_WEEK).astype(int)
panel["D"] = panel.treated * panel.post
panel["y_adj"] = np.log(panel.svc / panel.expd)   # mix-adjusted price index: revenue / revenue-at-list-price for the same services
panel["y"] = np.log(panel.rpv); panel["y_total"] = np.log(panel.rpv_total); panel["y_vis"] = np.log(panel.visits)
print(panel.shape, "| balanced:", panel.groupby("outlet_id").size().nunique() == 1)

# --- the claim: naive before/after at treated outlets (Q4 vs Q3)
q3 = panel[(panel.treated == 1) & panel.week.between(26, 38)]; q4 = panel[(panel.treated == 1) & (panel.week >= 39)]
naive = q4.svc.sum() / q4.visits.sum() / (q3.svc.sum() / q3.visits.sum()) - 1
ctl3 = panel[(panel.treated == 0) & panel.week.between(26, 38)]; ctl4 = panel[(panel.treated == 0) & (panel.week >= 39)]
ctl_chg = ctl4.svc.sum() / ctl4.visits.sum() / (ctl3.svc.sum() / ctl3.visits.sum()) - 1
print(f"Naive claim, treated outlets Q4 vs Q3: {naive:+.1%}")
print(f"Same comparison in the CONTROL region (no programme): {ctl_chg:+.1%}  <- this is season, not loyalty")
R["did_naive_pct"], R["did_control_seasonal_pct"] = float(100 * naive), float(100 * ctl_chg)

# %% [markdown]
# ### 5a. Estimator: two-way fixed effects with outlet-clustered inference
# `log(rpv_gt) = a_g + l_t + beta * D_gt + e_gt`, with D = 1 for Coimbatore outlets from week 39. With **22 clusters** the usual clustered
# SE is too optimistic, so three safeguards are reported: t-distribution with G-1 df, a **pairs cluster bootstrap**, and a
# **wild-cluster bootstrap-t** p-value, plus a permutation (randomisation-inference) p-value.

# %%
def to_mat(df, col):
    return df.pivot(index="outlet_id", columns="week", values=col).sort_index().values
def dm(M): return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
def twfe(Y, D):
    Dt, Yt = dm(D), dm(Y); den = (Dt ** 2).sum()
    beta = (Dt * Yt).sum() / den; e = Yt - beta * Dt
    score = (Dt * e).sum(1); G = Y.shape[0]
    se = np.sqrt((score ** 2).sum() * G / (G - 1)) / den
    return beta, se
Dm = to_mat(panel, "D").astype(float); treated_g = panel.drop_duplicates("outlet_id").sort_values("outlet_id").treated.values
def did_report(col, label, B=2000):
    Y = to_mat(panel, col); G = Y.shape[0]
    b, se = twfe(Y, Dm); tcrit = stats.t.ppf(.975, G - 1); p_t = 2 * (1 - stats.t.cdf(abs(b / se), G - 1))
    # pairs cluster bootstrap (stratified by region so both groups always appear)
    ti, ci_ = np.where(treated_g == 1)[0], np.where(treated_g == 0)[0]; bs = np.empty(B)
    for i in range(B):
        idx = np.r_[rng.choice(ti, len(ti)), rng.choice(ci_, len(ci_))]; bs[i] = twfe(Y[idx], Dm[idx])[0]
    blo, bhi = np.percentile(bs, [2.5, 97.5])
    # wild cluster bootstrap-t, null imposed (Rademacher)
    Yt0 = dm(Y); ts = np.empty(B)
    for i in range(B):
        w = rng.choice([-1., 1.], G)[:, None]; bb, ss = twfe(dm(Yt0 * w), Dm); ts[i] = bb / ss
    p_wild = (np.abs(ts) >= abs(b / se)).mean()
    # permutation: reassign which outlets are "treated"
    perm = np.empty(B)
    for i in range(B):
        pi = rng.permutation(G); perm[i] = twfe(Y, Dm[pi])[0]
    p_perm = (np.abs(perm) >= abs(b)).mean()
    pe = pct(b, b - tcrit * se, b + tcrit * se); pb = pct(b, blo, bhi)
    return dict(label=label, beta_log=b, se=se, effect_pct=pe[0], ci_lo_pct=pe[1], ci_hi_pct=pe[2], boot_lo_pct=pb[1], boot_hi_pct=pb[2],
                p_cluster_t=p_t, p_wild_boot=p_wild, p_permutation=p_perm)
main = did_report("y", "Service revenue / visit (PRIMARY)")
adj = did_report("y_adj", "Mix-adjusted price index (precision-improved)")
total = did_report("y_total", "Total revenue / visit (service + attached retail)")
vis = did_report("y_vis", "Completed visits per week (volume)")
did_tab = pd.DataFrame([main, adj, total, vis]).set_index("label")
display(did_tab.round(4))
R["did_main"], R["did_adj"], R["did_total"], R["did_volume"] = main, adj, total, vis
print(f"TRUTH (synthetic): true effect on service revenue/visit at treated outlets = {truth['loyalty_true_att_service_revenue_per_visit_pct']:.2f}%")
print(f"Claimed (naive) {100*naive:.1f}%  ->  causal estimate {main['effect_pct']:.2f}% [{main['ci_lo_pct']:.2f}, {main['ci_hi_pct']:.2f}]")
print(f"Mix-adjusted (same model, less noise): {adj['effect_pct']:.2f}% [{adj['ci_lo_pct']:.2f}, {adj['ci_hi_pct']:.2f}]  (CI width {adj['ci_hi_pct']-adj['ci_lo_pct']:.2f} vs {main['ci_hi_pct']-main['ci_lo_pct']:.2f} pp)")

# 2x2 table (raw means) for the report
def mean_rpv(d): return d.svc.sum() / d.visits.sum()
pre_t, post_t_ = mean_rpv(panel[(panel.treated == 1) & (panel.post == 0)]), mean_rpv(panel[(panel.treated == 1) & (panel.post == 1)])
pre_c, post_c = mean_rpv(panel[(panel.treated == 0) & (panel.post == 0)]), mean_rpv(panel[(panel.treated == 0) & (panel.post == 1)])
R["did_2x2"] = dict(pre_treated=pre_t, post_treated=post_t_, pre_control=pre_c, post_control=post_c,
                    raw_did_pct=100 * ((post_t_ / pre_t) / (post_c / pre_c) - 1))
print("2x2 means:", {k: round(v, 1) for k, v in R["did_2x2"].items()})

# %% [markdown]
# ### 5b. Parallel-trends assumption - four checks, run on both outcomes
# 1. **Visual**: indexed series for both regions before launch.
# 2. **Event study**: week-by-week treatment-vs-control gap relative to week 38; pre-launch coefficients should hover around zero.
# 3. **Formal tests**: differential linear pre-trend, joint test on 4-week lead bins, placebo launch date inside the pre-period.
# 4. **Seasonality check**: the control region shows the same Q4 lift -> the confound the naive comparison missed.
#
# Raw revenue/visit is very noisy week to week (one extra bridal package at Rs 9,000 moves an outlet's weekly average by 4%),
# so every check is run on the raw outcome **and** on the mix-adjusted index.

# %%
long = panel.copy(); long["k"] = long.week - LAUNCH_WEEK
grp = lambda d: pd.factorize(d.outlet_id)[0]
# (1) indexed series
idxs = long.groupby(["region", "week"]).apply(lambda d: d.svc.sum() / d.visits.sum()).unstack(0)
idxs = idxs / idxs.loc[:12].mean()
fig, ax = plt.subplots(figsize=(7, 3.3))
ax.plot(idxs.index, idxs["Coimbatore"], color=C_T, label="Coimbatore (loyalty from wk 39)"); ax.plot(idxs.index, idxs["Tiruppur-Erode"], color=C_C, label="Tiruppur-Erode (control)")
ax.axvline(LAUNCH_WEEK - .5, color="k", ls="--", lw=.8); ax.axvspan(40, 43.9, color="#fde68a", alpha=.5, label="Diwali / festive weeks")
ax.set_xlabel("week of 2025"); ax.set_ylabel("revenue per visit (index, wk 0-12 = 1)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Q4 lifts both regions (season); Coimbatore lifts more"); fig.tight_layout(); fig.savefig(f"{FIG}/trends.png", dpi=200); plt.close(fig)

ks = [k for k in range(-LAUNCH_WEEK, N_WEEKS - LAUNCH_WEEK) if k != -1]
for k in ks: long[f"ev{k}"] = ((long.k == k) & (long.treated == 1)).astype(int)
EV_FML = " + ".join(f"Q('ev{k}')" for k in ks)

def pt_checks(ycol):
    out = {}
    # (2) event study, reference k = -1
    es = smf.ols(f"{ycol} ~ {EV_FML} + C(outlet_id) + C(week)", long).fit(cov_type="cluster", cov_kwds={"groups": grp(long)}, use_t=True)
    coef = pd.Series({k: es.params[f"Q('ev{k}')"] for k in ks}); ci = pd.DataFrame({k: es.conf_int().loc[f"Q('ev{k}')"] for k in ks}).T
    pre_c = coef[[k for k in ks if k < 0]]; post_c = coef[[k for k in ks if k >= 0]]
    out["event_study"] = dict(pre_mean=float(100 * pre_c.mean()), pre_max_abs=float(100 * pre_c.abs().max()), post_mean=float(100 * post_c.mean()),
                              weeks=ks, coef=[float(100 * coef[k]) for k in ks], lo=[float(100 * ci.loc[k, 0]) for k in ks], hi=[float(100 * ci.loc[k, 1]) for k in ks])
    # (3a) differential linear pre-trend
    pre = long[long.week < LAUNCH_WEEK].copy(); pre["t10"] = pre.week / 10
    lt = smf.ols(f"{ycol} ~ I(treated*t10) + C(outlet_id) + C(week)", pre).fit(cov_type="cluster", cov_kwds={"groups": grp(pre)}, use_t=True)
    kk = "I(treated * t10)"; sl, sci, sp = lt.params[kk], lt.conf_int().loc[kk].values, lt.pvalues[kk]
    # (3b) joint test on 4-week lead bins (weeks 36-38 = reference)
    pre["bin"] = pre.week // 4; pre.loc[pre.week >= 36, "bin"] = 99
    bins = sorted(b for b in pre.bin.unique() if b != 99)
    for b in bins: pre[f"b{b}"] = ((pre.bin == b) & (pre.treated == 1)).astype(int)
    jb = smf.ols(f"{ycol} ~ " + " + ".join(f"b{b}" for b in bins) + " + C(outlet_id) + C(week)", pre).fit(cov_type="cluster", cov_kwds={"groups": grp(pre)}, use_t=True)
    wt = jb.wald_test(", ".join(f"b{b} = 0" for b in bins), use_f=True, scalar=True)
    # (3c) placebo launch in week 26 (pre data only)
    pre["Dp"] = pre.treated * (pre.week >= 26)
    pl = smf.ols(f"{ycol} ~ Dp + C(outlet_id) + C(week)", pre).fit(cov_type="cluster", cov_kwds={"groups": grp(pre)}, use_t=True)
    pp = pct(pl.params["Dp"], *pl.conf_int().loc["Dp"].values)
    out.update(slope_per10w_pct=float(100 * sl), slope_lo=float(100 * sci[0]), slope_hi=float(100 * sci[1]), slope_p=float(sp),
               joint_F=float(wt.statistic), joint_p=float(wt.pvalue), joint_bins=len(bins),
               placebo_pct=float(pp[0]), placebo_lo=float(pp[1]), placebo_hi=float(pp[2]), placebo_p=float(pl.pvalues["Dp"]))
    return out
ptr, pta = pt_checks("y"), pt_checks("y_adj")
tab = pd.DataFrame({"raw revenue/visit": ptr, "mix-adjusted index": pta}).drop(index="event_study").T
display(tab.round(3))
for nm, o in (("raw", ptr), ("adjusted", pta)):
    e = o["event_study"]; print(f"[{nm}] pre-launch event-study coefs: mean={e['pre_mean']:.2f}, max|.|={e['pre_max_abs']:.2f} log-pts x100; post mean={e['post_mean']:.2f}")
R["parallel_trends_raw"], R["parallel_trends"] = ptr, pta   # 'parallel_trends' = adjusted
R["event_study"] = pta["event_study"]

fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=False)
for ax, o, ttl in zip(axs, (ptr, pta), ("Raw revenue / visit (noisy)", "Mix-adjusted price index")):
    e = o["event_study"]
    ax.axhline(0, color="k", lw=.8); ax.axvline(-.5, color="k", ls="--", lw=.8)
    ax.fill_between(e["weeks"], e["lo"], e["hi"], color=C_T, alpha=.18); ax.plot(e["weeks"], e["coef"], "-o", ms=2.5, color=C_T)
    ax.set_title(ttl); ax.set_xlabel("weeks relative to launch (0 = week 39; ref = -1)")
axs[0].set_ylabel("treated - control gap (log pts x100)")
fig.suptitle("Event study: treated-minus-control gap before and after launch", fontsize=10); fig.tight_layout(); fig.savefig(f"{FIG}/event_study.png", dpi=200); plt.close(fig)

# %% [markdown]
# ### 5c. Robustness - does the answer survive different choices?

# %%
def fit_did(df, extra="", y="y"):
    m = smf.ols(f"{y} ~ D + C(outlet_id) + C(week){extra}", df).fit(cov_type="cluster", cov_kwds={"groups": grp(df)}, use_t=True)
    return pct(m.params["D"], *m.conf_int().loc["D"].values) + (m.pvalues["D"],)
def rob(y):
    r = {}
    r["Baseline TWFE"] = fit_did(long, y=y)
    r["Outlet-specific linear trends"] = fit_did(long.assign(t=long.week), " + C(outlet_id):t", y=y)
    r["Excluding festive weeks (40-43)"] = fit_did(long[~long.week.between(40, 43)], y=y)
    r["Post-festive weeks only (44-50)"] = fit_did(long[(long.week < LAUNCH_WEEK) | (long.week >= 44)], y=y)
    r["Festive weeks only (39-43)"] = fit_did(long[(long.week < LAUNCH_WEEK) | long.week.between(39, 43)], y=y)
    r["Premium outlets only (4 vs 2)"] = fit_did(long[long.tier == "premium"], y=y)
    r["Standard outlets only (8 vs 8)"] = fit_did(long[long.tier == "standard"], y=y)
    return pd.DataFrame(r, index=["effect %", "CI lo", "CI hi", "p"]).T
rob_raw, rob_adj = rob("y"), rob("y_adj")
print("RAW revenue/visit"); display(rob_raw.round(3)); print("MIX-ADJUSTED index"); display(rob_adj.round(3))
R["did_robustness_raw"] = rob_raw.round(4).reset_index().rename(columns={"index": "spec"}).to_dict("records")
R["did_robustness"] = rob_adj.round(4).reset_index().rename(columns={"index": "spec"}).to_dict("records")
rob_tab = rob_raw

# %% [markdown]
# ## Part 6 - Who gained, who lost? Segmented DiD
# Same TWFE specification run inside each segment (outlet and week fixed effects, outlet-clustered CI) on the **mix-adjusted price index**
# (inside a small segment, raw revenue/visit is dominated by random service mix). Because we look at many segments,
# p-values are **Holm-adjusted**; unadjusted CIs are shown, so read them as exploratory.

# %%
def seg_did(col, rows):
    out = []
    for lvl, d in rows.groupby(col):
        gg = d.groupby(["outlet_id", "week"]).agg(visits=("appointment_id", "size"), svc=("amount_paid", "sum"), expd=("list_price", "sum")).reset_index()
        gg = gg[gg.visits >= 3]
        gg = gg.merge(outlets[["outlet_id", "loyalty_program"]], on="outlet_id")
        gg["y"] = np.log(gg.svc / gg.expd); gg["D"] = ((gg.loyalty_program == "Y") & (gg.week >= LAUNCH_WEEK)).astype(int)
        if gg.D.sum() == 0 or gg.outlet_id.nunique() < 6: continue
        m = smf.ols("y ~ D + C(outlet_id) + C(week)", gg).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(gg.outlet_id)[0]}, use_t=True)
        e = pct(m.params["D"], *m.conf_int().loc["D"].values)
        tp = d[(d.treated_outlet == 1) & (d.week >= LAUNCH_WEEK)]
        true_up = 100 * (tp.amount_paid.sum() / tp.price_cf.sum() - 1)
        share = tp.amount_paid.sum() / comp[(comp.treated_outlet == 1) & (comp.week >= LAUNCH_WEEK)].amount_paid.sum()
        out.append(dict(segment=col, level=lvl, visits_post_treated=len(tp), revenue_share=100 * share, effect_pct=e[0], ci_lo=e[1], ci_hi=e[2],
                        p=m.pvalues["D"], true_effect_pct=true_up))
    return out
comp["gender_seg"] = comp.client_gender.fillna("walk-in")
segs = []
for col in ["client_status", "category", "tier", "seniority"]: segs += seg_did(col, comp)
segs += seg_did("client_gender", comp[comp.identified])
seg = pd.DataFrame(segs)
seg["p_holm"] = multipletests(seg.p, method="holm")[1]
seg["verdict"] = np.where((seg.p_holm < .05) & (seg.effect_pct > 0), "GAIN", np.where((seg.p_holm < .05) & (seg.effect_pct < 0), "LOSS", "no clear effect"))
display(seg.round(3)); R["segments"] = seg.round(4).to_dict("records")

lab = seg.segment + ": " + seg.level.astype(str); order = np.arange(len(seg))[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
cols = [C_T if v == "GAIN" else (C_C if v == "LOSS" else C_G) for v in seg.verdict]
ax.hlines(order, seg.ci_lo, seg.ci_hi, color=cols, lw=2); ax.scatter(seg.effect_pct, order, color=cols, zorder=3)
ax.axvline(0, color="k", lw=.8); ax.set_yticks(order); ax.set_yticklabels(lab); ax.set_xlabel("DiD effect on service revenue / visit (%)")
ax.set_title("Segment effects (95% CI; blue = Holm-significant gain)"); fig.tight_layout(); fig.savefig(f"{FIG}/segments.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## Part 7 - Decision, assumptions and threats to validity
# Decision rules were fixed *before* looking at results (see design document):
# * **GO** - CI of the primary effect excludes 0 *and* all guardrails pass *and* identification checks pass.
# * **NO-GO** - CI excludes 0 in the harmful direction, or a guardrail fails.
# * **EXTEND** - CI includes 0, or identification checks are shaky, or only a short/seasonal window is observed.

# %%
ab_go = (ret_reach["ci_lo_pp"] > 0) and bool(guard.PASS.all()) and (chi2b.pvalue > .01)
pt_adj = R["parallel_trends"]; pt_raw = R["parallel_trends_raw"]
ok = lambda o: (o["slope_p"] > .05) and (o["joint_p"] > .05) and (o["placebo_p"] > .05)
pt_ok_adj, pt_ok_raw = ok(pt_adj), ok(pt_raw)
did_sig_raw, did_sig_adj = main["ci_lo_pct"] > 0, adj["ci_lo_pct"] > 0
late = rob_adj.loc["Post-festive weeks only (44-50)"]; persist = late["CI lo"] > 0
loyalty_go = did_sig_adj and did_sig_raw and pt_ok_adj and persist
print(f"A/B reminder : lower CI {ret_reach['ci_lo_pp']:.2f} pp > 0? {ret_reach['ci_lo_pp']>0} | guardrails pass? {bool(guard.PASS.all())} | SRM resolved? {chi2b.pvalue>.01}  ->  {'GO' if ab_go else 'EXTEND / NO-GO'}")
print(f"Loyalty (DiD): CI excludes 0 raw/adjusted? {did_sig_raw}/{did_sig_adj} | parallel trends pass raw/adjusted? {pt_ok_raw}/{pt_ok_adj} | persists post-festive? {persist} "
      f"({late['effect %']:.2f}% [{late['CI lo']:.2f}, {late['CI hi']:.2f}])  ->  {'GO (claim restated)' if loyalty_go else 'EXTEND'}")
print(f"Claimed uplift ~{100*naive:.1f}% vs causal {adj['effect_pct']:.1f}% [{adj['ci_lo_pct']:.1f}, {adj['ci_hi_pct']:.1f}] -> about {100*(1-adj['effect_pct']/(100*naive)):.0f}% of the claim is season / noise")
R["decision"] = dict(ab="GO" if ab_go else "EXTEND", loyalty="GO" if loyalty_go else "EXTEND", did_ci_excludes_zero_raw=bool(did_sig_raw), did_ci_excludes_zero_adj=bool(did_sig_adj),
                     parallel_trends_ok_raw=bool(pt_ok_raw), parallel_trends_ok_adj=bool(pt_ok_adj), persists_post_festive=bool(persist),
                     post_festive_adj=dict(effect=float(late["effect %"]), lo=float(late["CI lo"]), hi=float(late["CI hi"])),
                     claim_share_not_causal_pct=float(100 * (1 - adj["effect_pct"] / (100 * naive))))

# validation against ground truth (only possible with synthetic data)
R["truth"] = truth
cmp_ = pd.DataFrame([
    ["WhatsApp retention effect (pp)", ret_reach["diff_pp"], ret_reach["ci_lo_pp"], ret_reach["ci_hi_pp"], truth["ab_true_retention_effect_among_reachable_pp"]],
    ["Loyalty effect, service rev/visit (%)", main["effect_pct"], main["ci_lo_pct"], main["ci_hi_pct"], truth["loyalty_true_att_service_revenue_per_visit_pct"]],
    ["Loyalty effect, mix-adjusted index (%)", adj["effect_pct"], adj["ci_lo_pct"], adj["ci_hi_pct"], truth["loyalty_true_att_service_revenue_per_visit_pct"]],
], columns=["estimand", "estimate", "CI lo", "CI hi", "truth"])
cmp_["truth inside CI"] = (cmp_.truth >= cmp_["CI lo"]) & (cmp_.truth <= cmp_["CI hi"]); display(cmp_.round(3))
R["validation"] = cmp_.round(4).to_dict("records")

# %% [markdown]
# ### What could make the causal estimate wrong?
# | # | Threat | Direction | Evidence / mitigation |
# |---|---|---|---|
# | 1 | **Parallel trends fails** - Coimbatore's festive/wedding season is stronger than Tiruppur-Erode's (different demand mix). | would **overstate** loyalty | pre-trend slope, lead-bin test, placebo and outlet-specific trends all reported; the control region's seasonal amplitude differs a little, so a small residual bias is possible |
# | 2 | **Interaction of season and treatment** - points may be redeemed/earned more in festive weeks, so the average effect is not a steady-state effect. | ambiguous | festive-only vs post-festive estimates in 5c; only 12 post weeks exist -> reason to extend before scaling |
# | 3 | **Few clusters** (22 outlets) - clustered SEs too small. | CI too narrow | t(G-1), pairs bootstrap, wild-cluster bootstrap-t, permutation p |
# | 4 | **Control region not comparable** (prices ~12% lower, different demographics). | either | log outcome + outlet FE remove level differences; trends compared, not levels |
# | 5 | **Spillover / SUTVA** - Coimbatore clients visiting Tiruppur outlets (or reverse), stylists moving. | towards 0 | regions are ~50 km apart; unmeasured |
# | 6 | **Anticipation** - clients delay visits until points start. | either | lead coefficients just before launch are ~0 |
# | 7 | **Composition change** - the programme changes *who* visits (walk-ins -> members), so revenue/visit shifts without anyone paying more. | either | volume DiD and walk-in segment reported; fixed outlet FE, service-mix by segment |
# | 8 | **Other concurrent changes** (price lists, staff, ad campaigns) in Coimbatore in Q4. | either | cannot be ruled out with observational data; ask operations |
# | 9 | **Measurement** - no-shows hidden as cancellations; service-name mapping; walk-ins unidentified. | small | recovery precision/recall, mapping accuracy, and policy for walk-ins documented in Part 1 |
# | 10 | **Multiple comparisons / forking paths** in segments. | false positives | Holm correction; segments treated as exploratory |
# | 11 | **A/B**: SRM and non-random missingness. | upward | SRM diagnosed; analysis restricted to the population untouched by the bug; full-sample result shown |
# | 12 | **A/B**: novelty effect, 60-day window only, conditional metrics (rev/visit among returners) are post-treatment. | upward / n.a. | treated as guardrails only; recommend 6-month holdback |

# %%
with open(f"{ROOT}/results.json", "w") as fh:
    json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved results.json; figures:", sorted(os.listdir(FIG)))
