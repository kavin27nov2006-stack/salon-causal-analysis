"""
Synthetic data generator - Coimbatore salon & spa chain (22 outlets).

Produces (in ../data):
  outlets.csv, stylists.csv, appointments.csv, product_sales.csv,
  experiment_clients.csv
and (in ../ground_truth, used ONLY to validate cleaning / estimators):
  appointments_truth.csv, truth.json

Deliberately planted data problems (as in the brief):
  1. No-shows are logged as status='cancelled' (indistinguishable by status).
  2. Service names differ by outlet (spelling / abbreviations / case / spaces).
  3. Walk-ins have no client_id.
Planted causal structure:
  * Loyalty programme launched 2025-10-06 at the 12 Coimbatore outlets.
    Control region = 10 Tiruppur/Erode outlets.
  * Festive + wedding season (Oct-Dec) lifts prices/volume in BOTH regions,
    so a naive pre/post comparison overstates the effect.
  * True loyalty effect is heterogeneous (walk-ins: zero, bridal: zero, ...).
  * Control region seasonal amplitude is 95% of treated -> small violation of
    parallel trends in logs (an honest threat to validity).
  * A/B experiment (WhatsApp rebooking reminder) with a planted sample-ratio
    mismatch caused by a "no WhatsApp number" export bug in the treatment arm.
"""
import json
import os

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TRUTH = os.path.join(ROOT, "ground_truth")
os.makedirs(DATA, exist_ok=True)
os.makedirs(TRUTH, exist_ok=True)

# ----------------------------------------------------------------- calendar
START = pd.Timestamp("2025-01-06")          # Monday
N_DAYS = 357                                # 51 full weeks -> ends 2025-12-28
LAUNCH_DAY = 273                            # 2025-10-06 (week 39)
LAUNCH_DATE = START + pd.Timedelta(days=LAUNCH_DAY)
days = np.arange(N_DAYS)
dates = START + pd.to_timedelta(days, unit="D")
dow = dates.dayofweek.values


def window(a, b):
    return ((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))).astype(float)


# additive seasonal terms (before regional amplitude)
season_price = (
    0.030 * window("2025-01-10", "2025-01-16")      # Pongal
    + 0.020 * window("2025-04-14", "2025-05-25")    # summer weddings / TN new year
    + 0.060 * window("2025-10-13", "2025-11-09")    # Diwali / festive
    + 0.035 * window("2025-11-10", "2025-12-28")    # wedding season
    + 0.010 * np.sin(2 * np.pi * days / 365)
)
season_vol = (
    0.08 * window("2025-01-10", "2025-01-16")
    + 0.05 * window("2025-04-14", "2025-05-25")
    + 0.14 * window("2025-10-13", "2025-11-09")
    + 0.07 * window("2025-11-10", "2025-12-28")
    + 0.03 * np.sin(2 * np.pi * days / 365)
)
dow_factor = np.array([0.95, 0.80, 0.90, 0.95, 1.05, 1.30, 1.25])[dow]
trend = 1 + 0.00008 * days                          # mild price inflation, both regions

# ------------------------------------------------------------------ outlets
N_OUT = 22
N_TREAT = 12
outlet_ids = [f"O{i:02d}" for i in range(1, N_OUT + 1)]
treated = np.array([i < N_TREAT for i in range(N_OUT)])
region = np.where(treated, "Coimbatore", "Tiruppur-Erode")
tier = np.array(
    ["premium"] * 4 + ["standard"] * 8      # treated
    + ["premium"] * 2 + ["standard"] * 8    # control
)
cbe_areas = ["RS Puram", "Gandhipuram", "Peelamedu", "Saibaba Colony", "Race Course",
             "Singanallur", "Vadavalli", "Ukkadam", "Town Hall", "Kuniyamuthur",
             "Saravanampatti", "Thudiyalur"]
ctl_areas = ["Tiruppur Kumaran Rd", "Tiruppur Avinashi", "Erode Brough Rd",
             "Erode Perundurai Rd", "Tiruppur Palladam", "Erode Surampatti",
             "Tiruppur Anupparpalayam", "Erode Bhavani", "Tiruppur Kangeyam", "Erode Chithode"]
areas = cbe_areas + ctl_areas
outlets = pd.DataFrame({
    "outlet_id": outlet_ids,
    "outlet_name": [f"Glow {a}" for a in areas],
    "city": ["Coimbatore"] * N_TREAT + ["Tiruppur" if "Tiruppur" in a else "Erode" for a in ctl_areas],
    "region": region,
    "tier": tier,
    "n_chairs": rng.integers(5, 12, N_OUT),
    "loyalty_program": np.where(treated, "Y", "N"),
    "loyalty_launch_date": np.where(treated, LAUNCH_DATE.strftime("%Y-%m-%d"), ""),
})

price_factor_outlet = (
    np.where(tier == "premium", 1.25, 1.0)
    * np.where(treated, 1.0, 0.88)
    * rng.normal(1, 0.04, N_OUT)
)
base_daily = np.where(tier == "premium", 27.0, 30.0) * rng.lognormal(0, 0.10, N_OUT)
region_amp = np.where(treated, 1.0, 0.95)

# outlet x week random shocks to price level (local events, staff mix...)
N_WEEKS = N_DAYS // 7
week_shock = np.exp(rng.normal(0, 0.012, (N_OUT, N_WEEKS)))

# ---------------------------------------------------------------- stylists
sty_rows = []
for o in range(N_OUT):
    for k in range(8):
        sen = rng.choice(["junior", "senior", "master"], p=[0.45, 0.40, 0.15])
        sty_rows.append((f"S{o + 1:02d}{k + 1:02d}", outlet_ids[o], sen,
                         (pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(rng.integers(0, 2200)))).strftime("%Y-%m-%d")))
stylists = pd.DataFrame(sty_rows, columns=["stylist_id", "outlet_id", "seniority", "joined_date"])
sen_mult = {"junior": 0.95, "senior": 1.00, "master": 1.15}

# ---------------------------------------------------------------- services
CANON = ["Haircut", "Hair Colour", "Hair Spa", "Keratin Treatment", "Facial", "Cleanup",
         "Mani-Pedi", "Body Massage", "Waxing", "Bridal Package"]
CATEGORY = {"Haircut": "Hair", "Hair Colour": "Hair", "Hair Spa": "Hair", "Keratin Treatment": "Hair",
            "Facial": "Skin", "Cleanup": "Skin", "Mani-Pedi": "Spa & Nails",
            "Body Massage": "Spa & Nails", "Waxing": "Grooming", "Bridal Package": "Bridal"}
BASE_PRICE = {"Haircut": 450, "Hair Colour": 2200, "Hair Spa": 1400, "Keratin Treatment": 5500,
              "Facial": 1300, "Cleanup": 700, "Mani-Pedi": 1100, "Body Massage": 2400,
              "Waxing": 600, "Bridal Package": 9000}
P_IDENT = np.array([.24, .10, .10, .03, .13, .09, .12, .06, .11, .02]); P_IDENT /= P_IDENT.sum()
P_WALK = np.array([.36, .06, .06, .01, .08, .10, .12, .04, .17, .00]); P_WALK /= P_WALK.sum()
CAT_UPLIFT = {"Hair": 0.030, "Skin": 0.060, "Spa & Nails": 0.070, "Grooming": 0.020, "Bridal": 0.0}
TIER_UPLIFT_MULT = {"premium": 0.5, "standard": 1.15}

VARIANTS = {
    "Haircut": ["Haircut", "Hair Cut", "HC Ladies", "Cut & Style", "Gents Haircut"],
    "Hair Colour": ["Hair Colour", "Hair Color", "Global Colour", "Colour - Full", "Hair Coloring"],
    "Hair Spa": ["Hair Spa", "HairSpa", "Hair Spa Treatment", "Spa - Hair", "Hair Spa (Loreal)"],
    "Keratin Treatment": ["Keratin Treatment", "Keratin", "Keratin Smoothing", "Smoothening - Keratin", "Keratin Therapy"],
    "Facial": ["Facial", "Face Facial", "Gold Facial", "Facial - Fruit", "Skin Facial"],
    "Cleanup": ["Cleanup", "Clean Up", "Face Cleanup", "De-Tan Cleanup", "Skin Clean-up"],
    "Mani-Pedi": ["Manicure Pedicure", "Mani-Pedi", "Mani & Pedi", "Manicure+Pedicure", "Pedicure & Manicure"],
    "Body Massage": ["Body Massage", "Full Body Massage", "Massage - Body", "Aroma Massage", "Body Spa Massage"],
    "Waxing": ["Waxing", "Wax - Full Arms Legs", "Waxing Package", "Rica Waxing", "Wax"],
    "Bridal Package": ["Bridal Makeup", "Bridal Package", "Bride Makeup", "Wedding Makeup", "Bridal Makeup & Hair"],
}
# each outlet uses 2 of the 5 spellings for every service (70/30 split)
outlet_variants = {
    (o, s): rng.choice(5, 2, replace=False) for o in range(N_OUT) for s in range(len(CANON))
}

N_CLIENT_POOL = 2600
client_gender_pool = {o: rng.choice(["F", "M"], N_CLIENT_POOL, p=[0.70, 0.30]) for o in range(N_OUT)}
client_w = {o: rng.gamma(1.5, 1.0, N_CLIENT_POOL) for o in range(N_OUT)}
client_cdf = {o: np.cumsum(client_w[o]) / client_w[o].sum() for o in range(N_OUT)}

WALKIN_SHARE = 0.18
P_NOSHOW, P_NOSHOW_TREAT = 0.070, 0.062
P_CANCEL = 0.090

# ----------------------------------------------------------- appointments
frames, truth_frames = [], []
for o in range(N_OUT):
    mu = (base_daily[o] * dow_factor * (1 + region_amp[o] * season_vol)
          * np.where(treated[o] & (days >= LAUNCH_DAY), 1.02, 1.0))
    cnt = rng.poisson(mu)
    n = cnt.sum()
    day = np.repeat(days, cnt)
    wk = np.minimum(day // 7, N_WEEKS - 1)
    walkin = rng.random(n) < WALKIN_SHARE

    svc = np.where(walkin,
                   rng.choice(len(CANON), n, p=P_WALK),
                   rng.choice(len(CANON), n, p=P_IDENT))

    # stylist
    my = stylists[stylists.outlet_id == outlet_ids[o]].reset_index(drop=True)
    w_all = np.ones(8)
    w_br = my.seniority.map({"junior": 0.0, "senior": 1.0, "master": 2.0}).values
    if w_br.sum() == 0:
        w_br = np.ones(8)
    sidx = rng.choice(8, n, p=w_all / w_all.sum())
    bridal = svc == CANON.index("Bridal Package")
    sidx[bridal] = rng.choice(8, bridal.sum(), p=w_br / w_br.sum())
    sty_id = my.stylist_id.values[sidx]
    sty_m = my.seniority.map(sen_mult).values[sidx]

    # client
    cidx = np.searchsorted(client_cdf[o], rng.random(n))
    cidx = np.minimum(cidx, N_CLIENT_POOL - 1)
    client_id = np.where(walkin, None, np.char.add(f"CL-{outlet_ids[o]}-", np.char.zfill(cidx.astype(str), 4)))
    gender = np.where(walkin, None, client_gender_pool[o][cidx])

    # status
    u = rng.random(n)
    p_ns = np.where(treated[o] & (day >= LAUNCH_DAY), P_NOSHOW_TREAT, P_NOSHOW)
    p_ns = np.where(walkin, 0.0, p_ns)
    p_ca = np.where(walkin, 0.0, P_CANCEL)
    is_noshow = u < p_ns
    is_cancel = (u >= p_ns) & (u < p_ns + p_ca)
    completed = ~(is_noshow | is_cancel)

    # cancellation timestamp offset (minutes relative to scheduled start; >0 = after start)
    off = np.full(n, np.nan)
    # genuine no-shows: auto-marked 10-90 min after start; 5% marked late by reception (before-start looking)
    ns_idx = np.where(is_noshow)[0]
    ns_off = rng.uniform(10, 90, ns_idx.size)
    late_mark = rng.random(ns_idx.size) < 0.05
    ns_off[late_mark] = -rng.uniform(30, 120, late_mark.sum())
    off[ns_idx] = ns_off
    # genuine cancels: 60-3000 min before; 5% cancelled in the last 30 min (look like no-shows)
    ca_idx = np.where(is_cancel)[0]
    ca_off = -rng.uniform(60, 3000, ca_idx.size)
    last_min = rng.random(ca_idx.size) < 0.05
    ca_off[last_min] = -rng.uniform(0, 30, last_min.sum())
    off[ca_idx] = ca_off

    # price
    cat = np.array([CATEGORY[CANON[s]] for s in svc])
    base = np.array([BASE_PRICE[c] for c in CANON])[svc]
    price_cf = (base * price_factor_outlet[o] * (1 + region_amp[o] * season_price[day])
                * week_shock[o, wk] * trend[day] * sty_m * rng.lognormal(0, 0.10, n))
    post_t = treated[o] & (day >= LAUNCH_DAY)
    cat_up = np.array([CAT_UPLIFT[c] for c in cat])
    uplift = np.where(post_t & ~walkin, cat_up * TIER_UPLIFT_MULT[tier[o]], 0.0)
    price = price_cf * (1 + uplift)
    amount = np.where(completed, price, 0.0).round(0)

    # raw service name
    vi = outlet_variants
    pick_second = rng.random(n) < 0.30
    raw = np.empty(n, dtype=object)
    for s, cname in enumerate(CANON):
        m = svc == s
        v = VARIANTS[cname]
        a, b = vi[(o, s)]
        raw[m] = np.where(pick_second[m], v[b], v[a])
    noisy = rng.random(n) < 0.08
    for i in np.where(noisy)[0]:
        r = rng.integers(0, 3)
        raw[i] = raw[i].lower() if r == 0 else (raw[i].upper() if r == 1 else " " + raw[i] + "  ")

    hour = rng.integers(10, 20, n)
    minute = rng.choice([0, 15, 30, 45], n)
    start_ts = dates[day] + pd.to_timedelta(hour * 60 + minute, unit="m")

    channel = np.where(walkin, "walk-in", rng.choice(["app", "phone", "whatsapp"], n, p=[0.40, 0.35, 0.25]))

    f = pd.DataFrame({
        "outlet_id": outlet_ids[o],
        "appt_start": start_ts,
        "client_id": client_id,
        "client_gender": gender,
        "stylist_id": sty_id,
        "service_name_raw": raw,
        "booking_channel": channel,
        "status": np.where(completed, "completed", "cancelled"),
        "cancelled_offset_min": np.round(off, 0),
        "amount_paid": amount,
    })
    t = pd.DataFrame({
        "true_status": np.where(completed, "completed", np.where(is_noshow, "no_show", "cancelled")),
        "true_service": np.array(CANON)[svc],
        "service_category": cat,
        "is_walkin": walkin,
        "price_cf": np.where(completed, price_cf, 0.0).round(2),
        "uplift": uplift,
    })
    frames.append(f)
    truth_frames.append(t)

appts = pd.concat(frames, ignore_index=True)
truth_a = pd.concat(truth_frames, ignore_index=True)
order = np.argsort(appts.appt_start.values, kind="stable")
appts = appts.iloc[order].reset_index(drop=True)
truth_a = truth_a.iloc[order].reset_index(drop=True)
appts.insert(0, "appointment_id", [f"A{i:07d}" for i in range(1, len(appts) + 1)])
truth_a.insert(0, "appointment_id", appts.appointment_id.values)

# ----------------------------------------------------------- product sales
comp_idx = np.where(appts.status.values == "completed")[0]
walk = truth_a.is_walkin.values[comp_idx]
attach = rng.random(comp_idx.size) < np.where(walk, 0.12, 0.25)
att_idx = comp_idx[attach]
out_num = appts.outlet_id.str[1:].astype(int).values - 1
ap_day = ((appts.appt_start.dt.normalize() - START).dt.days).values

def prod_amount(o_arr, d_arr, size):
    return (rng.lognormal(np.log(550), 0.5, size) * price_factor_outlet[o_arr]
            * (1 + region_amp[o_arr] * season_price[d_arr])).round(0)

ps1 = pd.DataFrame({
    "outlet_id": appts.outlet_id.values[att_idx],
    "sale_date": (START + pd.to_timedelta(ap_day[att_idx], unit="D")),
    "appointment_id": appts.appointment_id.values[att_idx],
    "amount": prod_amount(out_num[att_idx], ap_day[att_idx], att_idx.size),
})
n_retail = int(0.05 * len(appts))
r_out = rng.integers(0, N_OUT, n_retail)
r_day = rng.integers(0, N_DAYS, n_retail)
ps2 = pd.DataFrame({
    "outlet_id": np.array(outlet_ids)[r_out],
    "sale_date": START + pd.to_timedelta(r_day, unit="D"),
    "appointment_id": None,
    "amount": prod_amount(r_out, r_day, n_retail),
})
prods = pd.concat([ps1, ps2], ignore_index=True).sort_values("sale_date").reset_index(drop=True)
prods.insert(0, "sale_id", [f"P{i:07d}" for i in range(1, len(prods) + 1)])

# ------------------------------------------------ A/B experiment (WhatsApp)
# Experiment: WhatsApp rebooking reminder 3 days after a visit, 8 weeks of enrolment,
# outcomes measured 60 days after each client's enrolment visit.
N_PER_ARM = 7000
N_TOT = 2 * N_PER_ARM
ex_outlet = rng.choice(np.arange(N_OUT), N_TOT)
is_new = rng.random(N_TOT) < 0.35
gender_e = rng.choice(["F", "M"], N_TOT, p=[0.70, 0.30])
lam = rng.gamma(1.2, 1.0, N_TOT)                                   # latent visits / 90d
price_c = np.exp(rng.normal(np.log(950), 0.45, N_TOT)) * np.where(tier[ex_outlet] == "premium", 1.2, 1.0)
pre_visits = np.where(is_new, 0, rng.poisson(2.0 * lam))
pre_spend = np.where(pre_visits > 0,
                     pre_visits * price_c * np.exp(rng.normal(0, 0.25, N_TOT)), 0.0).round(0)
tenure_days = np.where(is_new, 0, rng.integers(30, 1500, N_TOT))
# reachable on WhatsApp: less likely for low-engagement clients
p_wa = np.clip(0.97 - 0.30 * (lam < 0.55) - 0.08 * is_new, 0.05, 0.99)
has_wa = rng.random(N_TOT) < p_wa
enroll_week = rng.integers(1, 9, N_TOT)
assign = np.zeros(N_TOT, dtype=int)
assign[rng.permutation(N_TOT)[:N_PER_ARM]] = 1                     # 1 = treatment

# potential outcomes
logit = -0.35 + 2.0 * np.log(lam / 1.2) - 0.45 * is_new
p0 = 1 / (1 + np.exp(-logit))
delta = np.where(is_new, 0.065, 0.025) + np.where(gender_e == "F", 0.005, -0.010)
receives = (assign == 1) & has_wa                                   # message actually delivered
p_ret = np.clip(p0 + delta * receives, 0.01, 0.99)
retained = rng.random(N_TOT) < p_ret
visits = np.where(retained, 1 + rng.poisson(0.9 * lam), 0)
q_ns = np.where(receives, 0.065, 0.075)
noshows = rng.binomial(visits, q_ns / (1 - q_ns))
bookings = visits + noshows
rev = np.zeros(N_TOT)
for i in np.where(visits > 0)[0]:
    rev[i] = (price_c[i] * np.exp(rng.normal(0, 0.25, visits[i]))).sum()
opt_out = (assign == 1) & has_wa & (rng.random(N_TOT) < 0.018)

exp = pd.DataFrame({
    "client_id": [f"EX{i:06d}" for i in range(N_TOT)],
    "outlet_id": np.array(outlet_ids)[ex_outlet],
    "enroll_week": enroll_week,
    "variant": np.where(assign == 1, "treatment", "control"),
    "has_whatsapp": has_wa.astype(int),
    "gender": gender_e,
    "client_type": np.where(is_new, "new", "repeat"),
    "tenure_days": tenure_days,
    "outlet_tier": tier[ex_outlet],
    "pre_visits_90d": pre_visits,
    "pre_spend_90d": pre_spend,
    "retained_60d": retained.astype(int),
    "post_visits_60d": visits,
    "post_noshows_60d": noshows,
    "post_bookings_60d": bookings,
    "post_revenue_60d": rev.round(0),
    "whatsapp_opt_out": opt_out.astype(int),
})
# PLANTED BUG: export job drops treatment-arm clients with no WhatsApp number half the time
drop = (exp.variant == "treatment") & (exp.has_whatsapp == 0) & (rng.random(N_TOT) < 0.50)
exp = exp[~drop].reset_index(drop=True)

# --------------------------------------------------------------- save
appts_out = appts.copy()
appts_out["appt_start"] = appts_out["appt_start"].dt.strftime("%Y-%m-%d %H:%M")
prods["sale_date"] = prods["sale_date"].dt.strftime("%Y-%m-%d")
outlets.to_csv(os.path.join(DATA, "outlets.csv"), index=False)
stylists.to_csv(os.path.join(DATA, "stylists.csv"), index=False)
appts_out.to_csv(os.path.join(DATA, "appointments.csv"), index=False)
prods.to_csv(os.path.join(DATA, "product_sales.csv"), index=False)
exp.to_csv(os.path.join(DATA, "experiment_clients.csv"), index=False)
truth_a.to_csv(os.path.join(TRUTH, "appointments_truth.csv"), index=False)

# true ATT of loyalty on revenue per completed visit (service revenue only), treated outlets post-launch
a = appts.merge(truth_a, on="appointment_id")
a["post"] = a.appt_start >= LAUNCH_DATE
tt = a[(a.outlet_id.isin(outlet_ids[:N_TREAT])) & a.post & (a.true_status == "completed")]
att_pct = float(tt.amount_paid.sum() / tt.price_cf.sum() - 1)
att_ident = tt[~tt.is_walkin]
true_ret_effect = float(np.mean(delta[(assign == 1) & has_wa]))
truth = {
    "loyalty_true_att_service_revenue_per_visit_pct": round(100 * att_pct, 3),
    "loyalty_true_att_among_identified_pct": round(100 * float(att_ident.amount_paid.sum() / att_ident.price_cf.sum() - 1), 3),
    "ab_true_retention_effect_among_reachable_pp": round(100 * true_ret_effect, 3),
    "launch_date": str(LAUNCH_DATE.date()),
    "n_appointments": int(len(appts)),
    "n_product_sales": int(len(prods)),
    "n_experiment_clients": int(len(exp)),
    "seed": SEED,
}
with open(os.path.join(TRUTH, "truth.json"), "w") as fh:
    json.dump(truth, fh, indent=2)

print(json.dumps(truth, indent=2))
print("total rows (appts + product sales):", len(appts) + len(prods))
print(exp.variant.value_counts())
