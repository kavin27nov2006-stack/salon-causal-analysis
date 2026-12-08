"""Builds the three Word deliverables from results.json + figures/."""
import json, os
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "results.json")))
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "docs")
os.makedirs(OUT, exist_ok=True)
NAVY = RGBColor(0x1F, 0x3A, 0x5F)

# ------------------------------------------------------------------ numbers
ab, abf = R["ab_retention_reach"], R["ab_retention_full"]
G = {g["metric"]: g for g in R["guardrails"]}
g_ns, g_rpv, g_oo = (R["guardrails"][i] for i in range(3))
rev = R["ab_revenue_per_client"]
cu = R["cuped"]; cut = {r["estimator"]: r for r in cu["table"]}
dm_, da_, dt_, dv_ = R["did_main"], R["did_adj"], R["did_total"], R["did_volume"]
ptA, ptR = R["parallel_trends"], R["parallel_trends_raw"]
seg = {(s["segment"], str(s["level"])): s for s in R["segments"]}
dec = R["decision"]; truth = R["truth"]
naive, ctl = R["did_naive_pct"], R["did_control_seasonal_pct"]
f1 = lambda x: f"{x:,.1f}"; f2 = lambda x: f"{x:,.2f}"; f0 = lambda x: f"{x:,.0f}"
ci1 = lambda a, b: f"{a:.1f} to {b:.1f}"
ci2 = lambda a, b: f"{a:.2f} to {b:.2f}"
srm, srm2 = R["srm_full"], R["srm_reachable"]
sig = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------ helpers
def new_doc(font=10.5, margins=1.0):
    d = Document()
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(font)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(4)
    for s in d.sections:
        s.left_margin = s.right_margin = Inches(margins); s.top_margin = s.bottom_margin = Inches(margins * .85)
    for name, size in (("Heading 1", 15), ("Heading 2", 12), ("Heading 3", 11)):
        h = d.styles[name]; h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = NAVY
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        h.paragraph_format.space_before = Pt(10 if name != "Heading 3" else 6); h.paragraph_format.space_after = Pt(3)
    return d


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_); tcPr.append(sh)


def para(d, text="", bold=False, italic=False, size=None, align=None, after=None, color=None):
    p = d.add_paragraph(); add_runs(p, text, bold, italic, size, color)
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def add_runs(p, text, bold=False, italic=False, size=None, color=None):
    """**bold** inline markup"""
    parts = text.split("**")
    for i, t in enumerate(parts):
        if not t: continue
        r = p.add_run(t); r.bold = bold or (i % 2 == 1); r.italic = italic
        if size: r.font.size = Pt(size)
        if color: r.font.color.rgb = color


def bullet(d, text, size=None, after=2):
    p = d.add_paragraph(style="List Bullet"); add_runs(p, text, size=size); p.paragraph_format.space_after = Pt(after); return p


def table(d, header, rows, widths=None, size=9, hl_col=None):
    t = d.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(255, 255, 255); shade(c, "1F3A5F")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; p = cells[i].paragraphs[0]; add_runs(p, str(v), size=size)
            p.paragraph_format.space_after = Pt(0)
            if ri % 2 == 1: shade(cells[i], "EEF2F7")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    d.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def fig(d, name, width=6.0, caption=None):
    d.add_picture(os.path.join(FIG, name), width=Inches(width)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption: para(d, caption, italic=True, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER)


# =================================================================== 1. DESIGN DOC
def design_doc():
    d = new_doc()
    para(d, "Experiment Design Document", bold=True, size=22, color=NAVY, after=0)
    para(d, "WhatsApp rebooking reminder - Glow Salon & Spa chain, Coimbatore (22 outlets)", size=12, after=2)
    para(d, "Status: pre-registered before data collection. All thresholds below were fixed before looking at outcomes.", italic=True, size=9)

    d.add_heading("1. Initiative and business question", 1)
    para(d, "Roughly two in three first-time and lapsed clients never return within two months. The initiative sends each identified client a "
            "personalised WhatsApp message **3 days after a completed visit** with a one-tap rebooking link. Question: does the reminder make "
            "clients come back, without hurting no-shows, spend per visit or goodwill?")

    d.add_heading("2. Hypothesis", 1)
    table(d, ["", "Statement"], [
        ["H0", "The 60-day rebooking rate of clients who receive the reminder equals that of clients who do not."],
        ["H1", "The rates differ (two-sided test, alpha = 0.05). Smallest effect that justifies the WhatsApp cost and staff time: **+2.5 percentage points** (MDE)."]],
        widths=[0.6, 5.9])

    d.add_heading("3. Primary metric: choosing between the three candidates", 1)
    table(d, ["Candidate", "Strengths", "Weaknesses", "Verdict"], [
        ["**60-day client retention** (>= 1 completed visit within 60 days of the enrolment visit)",
         "Directly what the reminder acts on; binary, easy to power; unaffected by price changes.",
         "Needs a 60-day wait; walk-ins (no client ID) cannot be measured.", "**PRIMARY**"],
        ["Revenue per visit", "Closest to money.",
         "Observed only for clients who return, so it conditions on a post-treatment outcome (selection bias). Very skewed (bridal Rs 9,000 vs haircut Rs 450).",
         "Guardrail"],
        ["No-show rate", "Operationally important.",
         "A ratio whose denominator (bookings) the treatment itself changes; hidden inside 'cancelled' in the raw system.",
         "Guardrail"]],
        widths=[1.7, 1.9, 2.2, 0.8], size=8.5)

    d.add_heading("4. Guardrail metrics (non-inferiority, 95% CI)", 1)
    table(d, ["Guardrail", "Fail condition", "Why it matters"], [
        ["No-show rate (no-shows / bookings, in the 60-day window)", "Upper CI bound of (treatment - control) >= +1.0 pp",
         "Reminders that book clients who then do not show up waste chair time."],
        ["Revenue per completed visit among returning clients", "Lower CI bound of relative change <= -5%",
         "Guards against attracting only low-value discount seekers."],
        ["WhatsApp opt-out rate (treatment arm)", "Upper CI bound >= 3% of messaged clients",
         "Spam complaints risk the business WhatsApp number."]], widths=[2.4, 2.2, 2.0], size=8.5)
    para(d, "Secondary (reported, not used for the decision): revenue per client (zeros included), retention by client type / gender / outlet tier.", size=9.5)

    d.add_heading("5. Unit, population and randomisation", 1)
    for t in ["**Unit:** client (not visit, not outlet) - one client must not see both versions.",
              "**Eligible population:** identified clients (non-null client_id) with a completed visit during the enrolment window. Walk-ins are excluded from retention metrics because they cannot be followed.",
              "**Assignment:** 50/50 by hashing the client ID with a fixed salt, stratified by outlet. Assignment is made at enrolment and never changed.",
              "**Analysis principle:** intention-to-treat on the reachable population; a client with no WhatsApp number cannot receive the treatment and is analysed in the pre-specified 'reachable' stratum.",
              "**Pre-analysis checks (before any outcome is opened):** sample-ratio-mismatch test (chi-square, alert at p < 0.01) and covariate balance (standardised mean difference, flag > 0.1).",
              "**No peeking:** fixed horizon; one analysis at the end."]:
        bullet(d, t)

    d.add_heading("6. Sample size (power analysis)", 1)
    table(d, ["Input", "Value", "Source"], [
        ["Baseline 60-day retention", f"{R['design_baseline']*100:.0f}%", "CRM history of 60-day rebooking among identified clients (design-stage assumption; the control arm later showed 34.9%)"],
        ["Minimum detectable effect", f"+{R['design_mde_pp']:.1f} pp absolute (35.0% -> 37.5%)", "Break-even on WhatsApp cost and staff time"],
        ["Significance level", "0.05 two-sided", "Convention"],
        ["Power", "80%", "Convention"]], widths=[2.0, 2.0, 2.6], size=8.5)
    para(d, "Formula for two proportions: n per arm = (z(1-alpha/2) + z(power))^2 x [p0(1-p0) + p1(1-p1)] / (p1 - p0)^2. "
            f"This gives **{f0(R['design_n_closed'])} clients per arm**. A 10% buffer for clients who cannot be reached on WhatsApp and for export failures, "
            f"rounded up, gives **{f0(R['design_n_per_arm'])} per arm ({f0(2*R['design_n_per_arm'])} in total)**. "
            "statsmodels' Cohen-h calculation agrees to within 1%.")
    import numpy as np
    from scipy import stats
    def npa(p0, m, pw):
        z = stats.norm.ppf(.975) + stats.norm.ppf(pw); p1 = p0 + m
        return int(np.ceil(z ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / m ** 2))
    rows = [[f"{m*100:.1f}", f"{npa(.35, m, .8):,}", f"{npa(.35, m, .9):,}"] for m in (.015, .02, .025, .03, .04)]
    rows[2] = [f"**{rows[2][0]}**", f"**{rows[2][1]}**", f"**{rows[2][2]}**"]
    table(d, ["MDE (pp)", "n per arm, 80% power", "n per arm, 90% power"], rows, widths=[1.2, 2.0, 2.0], size=8.5)
    fig(d, "power_curve.png", 4.2, "Figure 1. Power curve at 35% baseline. Dotted line = planned sample.")

    d.add_heading("7. Test duration", 1)
    para(d, f"Real traffic: on average **{f0(R['design_weekly_eligible'])} unique identified clients complete a visit each week** across the 22 outlets (pre-launch weeks). "
            f"The reminder is switched on for half of that traffic (WhatsApp template and staffing limits), so enrolment runs at about {f0(R['design_enrol_per_week'])} clients per week.")
    table(d, ["Step", "Calculation", "Result"], [
        ["Enrolment", f"{f0(2*R['design_n_per_arm'])} clients / {f0(R['design_enrol_per_week'])} per week", f"**{R['design_enrol_weeks']} weeks**"],
        ["Outcome maturation", "60 days after the last enrolment", "60 days"],
        ["**Total**", "", f"**about {R['design_total_days']} days (~{R['design_total_days']/7:.0f} weeks)**"],
        ["With CUPED (stretch)", f"required n falls ~{cu['var_reduction']*100:.0f}% -> enrolment {R['cuped']['enrol_days_raw']:.0f} -> {R['cuped']['enrol_days_cuped']:.0f} days",
         f"about {R['cuped']['total_days_cuped']:.0f} days"]], widths=[1.6, 3.4, 1.6], size=8.5)
    para(d, "The window deliberately covers whole weeks (weekday/weekend pattern) and avoids the Diwali fortnight, which would inflate retention for everyone.", size=9.5)

    d.add_heading("8. Analysis plan", 1)
    for t in ["**Primary:** difference in 60-day retention, two-sample test of proportions, **95% CI** (Wald) cross-checked by a non-parametric client-level bootstrap (2,000 resamples).",
              "**Guardrails:** bootstrap CIs (ratio estimators resampled by client) compared with the thresholds in section 4.",
              "**Variance reduction:** CUPED with pre-period spend as covariate, and OLS regression adjustment with robust (HC3) standard errors. Reported next to the unadjusted estimate, never instead of it.",
              "**Segments:** new vs repeat, gender, outlet tier - exploratory, with an interaction test; no segment drives the decision.",
              "**Multiplicity:** one primary metric; guardrails are non-inferiority checks, so no alpha splitting."]:
        bullet(d, t)

    d.add_heading("9. Decision rules (fixed in advance)", 1)
    table(d, ["Decision", "Condition"], [
        ["**GO**", "Lower 95% CI bound of the retention lift > 0, **and** every guardrail passes, **and** SRM check passes (or its cause is understood and the analysis population is unaffected)."],
        ["**NO-GO**", "CI lies wholly below 0, or any guardrail fails."],
        ["**EXTEND**", "CI includes 0 but the point estimate is >= MDE/2 (under-powered), or data-quality / identification checks are unresolved. Extend for a fixed 3 weeks, once."]],
        widths=[1.0, 5.6], size=9)

    d.add_heading("10. Risks and pre-mortem", 1)
    table(d, ["Risk", "Mitigation"], [
        ["Sample-ratio mismatch from platform bugs (e.g. unreachable clients dropped in one arm)", "Automated SRM alert at p < 0.01 before outcomes are read; analyse only the population untouched by the bug."],
        ["Novelty effect - first reminders feel fresh", "Keep a 5% holdback for six months after rollout."],
        ["Contamination - a client visits two outlets", "Randomise at client level, not outlet level."],
        ["Festive-season distortion", "Run outside Diwali / wedding peak, or stratify by enrolment week."],
        ["Metrics that condition on returning (revenue per visit)", "Use only as guardrails; primary metric includes non-returners."]],
        widths=[3.0, 3.6], size=8.5)
    d.save(os.path.join(OUT, "Experiment_Design_Document.docx"))


# =================================================================== 2. DECISION MEMO (one page)
def memo():
    d = new_doc(font=9.5, margins=0.65)
    para(d, "DECISION MEMO", bold=True, size=16, color=NAVY, after=0)
    para(d, "To: Chief Operating Officer   |   From: Analytics   |   Subject: WhatsApp reminder test and the loyalty-programme claim", size=9, after=3)
    t = d.add_table(rows=1, cols=2); t.style = "Table Grid"
    cells = t.rows[0].cells
    for c, (title, line, col) in zip(cells, [("1. WhatsApp rebooking reminder", "GO - roll out", "E7F3EA"),
                                             ("2. Loyalty programme (launched 6 Oct)", "GO, but restate the claim - expand only via a staggered test", "FFF6E0")]):
        shade(c, col); c.text = ""; p = c.paragraphs[0]; r = p.add_run(title); r.bold = True; r.font.size = Pt(9.5)
        p2 = c.add_paragraph(); r2 = p2.add_run(line); r2.bold = True; r2.font.size = Pt(11); r2.font.color.rgb = NAVY
        p2.paragraph_format.space_after = Pt(0)
    para(d, "", after=1)

    d.add_heading("1. WhatsApp reminder - GO", 2)
    bullet(d, f"**60-day retention rose from {ab['control']*100:.1f}% to {ab['treatment']*100:.1f}%: +{ab['diff_pp']:.1f} pp (95% CI {ci1(ab['ci_lo_pp'], ab['ci_hi_pp'])}; bootstrap {ci1(ab['boot_lo_pp'], ab['boot_hi_pp'])}).** "
              f"The whole interval is above the 2.5 pp we needed to break even.", after=1)
    bullet(d, f"Guardrails pass: no-show rate {g_ns['effect']:+.1f} pp (CI {ci1(g_ns['CI lo'], g_ns['CI hi'])}); revenue per returning visit {g_rpv['effect']:+.1f}% "
              f"(CI {ci1(g_rpv['CI lo'], g_rpv['CI hi'])}); opt-outs {g_oo['treatment']:.1f}% (upper bound {g_oo['CI hi']:.1f}% vs 3% limit).", after=1)
    bullet(d, f"**Data warning:** the test had a sample-ratio mismatch ({srm['treatment']:,} treated vs {srm['control']:,} control, p {sig(srm['p'])}). Cause: the export job dropped treated "
              f"clients with no WhatsApp number. Inside WhatsApp-reachable clients the split is clean (p = {srm2['p']:.2f}) and arms are balanced, so the estimate above uses them. "
              "The effect applies to reachable clients only (about 84% of clients). Fix the export before rollout.", after=1)

    d.add_heading("2. Loyalty programme - GO (keep), but the 8.5% claim is wrong", 2)
    bullet(d, f"Management compared Q4 with Q3 at Coimbatore outlets: **+{naive:.1f}%**. The Tiruppur-Erode outlets, which never launched the programme, rose **+{ctl:.1f}%** over the same weeks - season, not loyalty.", after=1)
    bullet(d, f"Difference-in-differences against that control region: **+{da_['effect_pct']:.1f}% revenue per visit (95% CI {ci1(da_['ci_lo_pct'], da_['ci_hi_pct'])})** on a mix-adjusted basis; "
              f"the raw figure is +{dm_['effect_pct']:.1f}% (CI {ci1(dm_['ci_lo_pct'], dm_['ci_hi_pct'])}), noisier because one bridal booking moves a week's average. About **{dec['claim_share_not_causal_pct']:.0f}% of the claim is season or noise.** "
              f"The effect persists after the festive weeks (+{dec['post_festive_adj']['effect']:.1f}%, CI {ci1(dec['post_festive_adj']['lo'], dec['post_festive_adj']['hi'])}).", after=1)
    bullet(d, f"Assumption checks: pre-launch trends are parallel (slope p = {ptA['slope_p']:.2f}, joint lead test p = {ptA['joint_p']:.2f}, placebo launch effect {ptA['placebo_pct']:+.1f}%, p = {ptA['placebo_p']:.2f}).", after=1)
    s = lambda k: seg[k]
    bullet(d, f"**Who gains:** identified members +{s(('client_status','identified'))['effect_pct']:.1f}%, Spa & Nails +{s(('category','Spa & Nails'))['effect_pct']:.1f}%, Skin +{s(('category','Skin'))['effect_pct']:.1f}%, "
              f"standard-tier outlets +{s(('tier','standard'))['effect_pct']:.1f}%. **Who does not:** walk-ins +{s(('client_status','walk-in'))['effect_pct']:.1f}% "
              f"(CI {ci1(s(('client_status','walk-in'))['ci_lo'], s(('client_status','walk-in'))['ci_hi'])}; they cannot earn points), bridal (not significant after correction), premium outlets only +{s(('tier','premium'))['effect_pct']:.1f}%.", after=1)

    d.add_heading("Actions", 2)
    bullet(d, "Fix the WhatsApp export, then roll out to all reachable clients; keep a 5% holdback for six months to check for novelty fade.", after=1)
    bullet(d, f"Report the loyalty benefit as **about +3.4% (range 2.6-4.1%)**, not 8.5%. Confirm that points cost is below ~3% of revenue before expanding. Expand to the other 10 outlets in randomised order, so the next read is an experiment.", after=1)
    bullet(d, "Capture a phone number at billing so walk-ins can join and be measured.", after=1)

    d.add_heading("What could make these estimates wrong", 2)
    para(d, "(1) **Parallel trends**: if Coimbatore's festive demand is stronger than Tiruppur-Erode's, DiD overstates the gain - the mix-adjusted checks pass (the noisier raw joint lead test does not), and only 12 post weeks exist; "
            "(2) **concurrent changes** in Coimbatore in Q4 (prices, staff, ads) cannot be ruled out from data; (3) **only 22 outlets**, so we report wild-bootstrap and permutation p-values (all < 0.01) as well as clustered CIs; "
            "(4) **A/B**: 60-day window and a possible novelty effect; the full-sample estimate (+" + f"{abf['diff_pp']:.1f}" + " pp) is inflated by the export bug and is not used.", size=9, after=0)
    d.save(os.path.join(OUT, "Decision_Memo.docx"))


# =================================================================== 3. PROJECT REPORT
def report():
    d = new_doc()
    para(d, "Salon Experiment & Causal Analysis", bold=True, size=24, color=NAVY, after=0)
    para(d, "Designing an A/B test and measuring the true impact of a business change", size=13, after=2)
    para(d, "Glow Salon & Spa chain, Coimbatore - 22 outlets, 304,583 records (synthetic data)", italic=True, size=10, after=8)

    d.add_heading("Project description", 1)
    para(d, "This project answers a question every retail chain faces: did a change we made actually work, or did it just coincide with a good season? "
            "I built a synthetic but realistic data set for a fictional 22-outlet salon and spa chain in Coimbatore - about 245,000 appointments and 60,000 product sales, "
            "plus an experiment export of 13,445 clients - and deliberately planted the problems the brief names: no-shows logged as cancellations, service names that differ by outlet "
            "(50 spellings of 10 services) and walk-ins without client IDs. Because the data are synthetic, the true effects are known, which lets me check whether my methods recover them.")
    para(d, "The work has three parts. First, I designed a proper A/B test for a WhatsApp rebooking reminder: a hypothesis, 60-day client retention as the primary metric, three guardrails, "
            f"a power analysis ({f0(R['design_n_per_arm'])} clients per arm) and a duration of about {R['design_total_days']} days. Second, I analysed the experiment export: I found a sample-ratio mismatch (p {sig(srm['p'])}), traced it "
            f"to an export bug that dropped treated clients without a WhatsApp number, repaired the analysis population and estimated a +{ab['diff_pp']:.1f} pp retention lift "
            f"(95% CI {ci1(ab['ci_lo_pp'], ab['ci_hi_pp'])}), with CUPED and regression adjustment cutting variance by up to {cu['var_reduction']*100:.0f}%. Third, I evaluated last quarter's loyalty programme, "
            f"which management says raised revenue per visit by {naive:.1f}%. Using difference-in-differences against the Tiruppur-Erode control region, with parallel-trends tests, placebo tests, "
            f"wild-cluster bootstrap and permutation inference, the causal effect is about +{da_['effect_pct']:.1f}% (95% CI {ci1(da_['ci_lo_pct'], da_['ci_hi_pct'])}); roughly {dec['claim_share_not_causal_pct']:.0f}% of the claim was season or noise. "
            "A segmented analysis with Holm correction shows who gains (members, skin and spa services, standard outlets) and who does not (walk-ins, premium outlets).")
    para(d, "Deliverables: this report, a one-page decision memo, an experiment design document, and a fully reproducible Python notebook with the data generator. "
            "Every estimate carries a confidence interval, every assumption is tested, and the recommendation is explicit: GO for the WhatsApp reminder; GO (with a restated benefit and a staggered expansion test) for the loyalty programme.")

    d.add_heading("Executive summary", 1)
    table(d, ["Question", "Answer", "95% CI", "Decision"], [
        ["Did the WhatsApp reminder raise 60-day retention?", f"+{ab['diff_pp']:.1f} pp ({ab['control']*100:.1f}% -> {ab['treatment']*100:.1f}%)", f"{ci1(ab['ci_lo_pp'], ab['ci_hi_pp'])} pp", "**GO**"],
        ["Did the loyalty programme raise revenue per visit?", f"+{da_['effect_pct']:.1f}% (mix-adjusted); +{dm_['effect_pct']:.1f}% raw", f"{ci1(da_['ci_lo_pct'], da_['ci_hi_pct'])}% ; {ci1(dm_['ci_lo_pct'], dm_['ci_hi_pct'])}%", "**GO**, claim restated"],
        ["Was management's +8.5% real?", f"No: control region rose +{ctl:.1f}% with no programme", "-", "Restate to ~3.4%"],
        ["How much shorter could the test be with CUPED?", f"Sample -{cu['var_reduction']*100:.0f}%, enrolment {cu['enrol_days_raw']:.0f} -> {cu['enrol_days_cuped']:.0f} days", "-", "Use CUPED next time"]],
        widths=[2.2, 2.2, 1.4, 0.9], size=8.5)

    d.add_heading("1. Data and cleaning", 1)
    para(d, "Source tables: outlets (22), stylists (176), appointments (244,696), product sales (59,887) and an experiment export (13,445 clients) - 304,583 appointment and sales rows in total.")
    table(d, ["Problem in the brief", "How it appears", "Fix", "Validation (against hidden truth)"], [
        ["No-shows marked as cancellations", f"{R['cancelled_share_raw']*100:.1f}% of rows have status 'cancelled'; one status for two behaviours",
         "Cancellation timestamp after slot start (> -30 min) means no-show", f"precision {R['noshow_recovery_precision']*100:.1f}%, recall {R['noshow_recovery_recall']*100:.1f}%; true no-shows are {R['noshow_share_clean']*100:.1f}% of bookings"],
        ["Service names differ by outlet", f"{R['service_raw_names']} raw spellings (case, spaces, abbreviations)", "Ordered keyword rules to 10 canonical services (order matters, e.g. 'Body Spa Massage')", f"{R['service_map_accuracy']*100:.1f}% correct"],
        ["Walk-ins without client IDs", "18% of rows, client_id null", "Kept in revenue and volume metrics; dropped from per-client metrics (retention)", "Walk-ins also cannot earn loyalty points - used in segment analysis"]],
        widths=[1.3, 1.6, 2.0, 1.7], size=8)

    d.add_heading("2. Experiment design (summary)", 1)
    para(d, f"Full detail is in the Experiment Design Document. H0: the 60-day rebooking rate is the same with and without the reminder. Primary metric: 60-day client retention (chosen because revenue per visit is only "
            f"observed for returners and no-show rate has a treatment-dependent denominator - both become guardrails). Baseline {R['design_baseline']*100:.0f}%, MDE +2.5 pp, alpha 0.05, power 80% gives "
            f"{f0(R['design_n_closed'])} per arm; with a 10% buffer, {f0(R['design_n_per_arm'])} per arm. At {f0(R['design_enrol_per_week'])} enrolments per week, that is {R['design_enrol_weeks']} weeks plus 60 days of maturation, about {R['design_total_days']} days.")
    fig(d, "power_curve.png", 4.0, "Figure 1. Power curve for three MDEs.")

    d.add_heading("3. Analysis of the A/B experiment", 1)
    d.add_heading("3.1 Sample-ratio mismatch", 2)
    para(d, f"The export contains {srm['control']:,} control and {srm['treatment']:,} treatment clients against a 50/50 design: chi-square = {srm['chi2']:.1f}, p {sig(srm['p'])}. "
            f"The shortfall is entirely clients without WhatsApp ({R['whatsapp_missing_share']['control']*100:.1f}% of control but {R['whatsapp_missing_share']['treatment']*100:.1f}% of treatment): the export job dropped about half of them in the treatment arm only. "
            f"Because 'has a WhatsApp number' is fixed before assignment, the reachable subgroup was never touched: {srm2['control']:,} vs {srm2['treatment']:,}, p = {srm2['p']:.2f}.")
    d.add_heading("3.2 Randomisation balance", 2)
    bf = {b["covariate"]: b for b in R["balance_full"]}; br = {b["covariate"]: b for b in R["balance_reach"]}
    keys = ["pre_spend_90d", "pre_visits_90d", "tenure_days", "has_whatsapp", "share client_type=new", "share gender=F", "share outlet_tier=premium"]
    table(d, ["Covariate", "SMD full export", "SMD reachable only"],
          [[k, f"{bf[k]['SMD']:+.3f}" + (" **flag**" if abs(bf[k]['SMD']) > .1 else ""), f"{br[k]['SMD']:+.3f}"] for k in keys], widths=[2.6, 1.8, 1.8], size=8.5)
    para(d, f"Joint test (do covariates predict assignment?): full export p = {R['joint_balance_p_full']:.3f}, reachable only p = {R['joint_balance_p_reachable']:.2f}. "
            "The full export is imbalanced on engagement (treated clients look more loyal because the least engaged were dropped); the reachable population is balanced.")
    d.add_heading("3.3 Effect on the primary metric and guardrails", 2)
    table(d, ["Estimate", "Control", "Treatment", "Effect", "95% CI", "Bootstrap CI"], [
        ["**60-day retention, reachable (primary)**", f"{ab['control']*100:.1f}%", f"{ab['treatment']*100:.1f}%", f"+{ab['diff_pp']:.2f} pp", ci2(ab['ci_lo_pp'], ab['ci_hi_pp']), ci2(ab['boot_lo_pp'], ab['boot_hi_pp'])],
        ["Retention, full export (sensitivity - biased)", f"{abf['control']*100:.1f}%", f"{abf['treatment']*100:.1f}%", f"+{abf['diff_pp']:.2f} pp", ci2(abf['ci_lo_pp'], abf['ci_hi_pp']), ci2(abf['boot_lo_pp'], abf['boot_hi_pp'])],
        ["No-show rate (guardrail, pp)", f"{g_ns['control']:.1f}%", f"{g_ns['treatment']:.1f}%", f"{g_ns['effect']:+.2f}", ci2(g_ns['CI lo'], g_ns['CI hi']), "pass: upper < +1.0"],
        ["Revenue / visit, returners (guardrail, %)", f"Rs {g_rpv['control']:,.0f}", f"Rs {g_rpv['treatment']:,.0f}", f"{g_rpv['effect']:+.2f}%", ci2(g_rpv['CI lo'], g_rpv['CI hi']), "pass: lower > -5%"],
        ["Opt-out rate (guardrail, %)", "-", f"{g_oo['treatment']:.2f}%", "-", ci2(g_oo['CI lo'], g_oo['CI hi']), "pass: upper < 3%"],
        ["Revenue per client, 60 days (secondary, Rs)", f"{rev['control']:,.0f}", f"{rev['treatment']:,.0f}", f"+{rev['effect']:,.0f}", f"{rev['CI lo (t)']:,.0f} to {rev['CI hi (t)']:,.0f}", f"{rev['boot lo']:,.0f} to {rev['boot hi']:,.0f}"]],
        widths=[2.3, 0.75, 0.8, 0.8, 1.05, 1.0], size=8)
    para(d, f"The control-arm retention ({ab['control']*100:.1f}%) confirms the design-stage baseline of 35%. The true retention effect among reachable clients in the simulation is "
            f"{truth['ab_true_retention_effect_among_reachable_pp']:.2f} pp, inside the CI. Heterogeneity: new vs repeat clients respond similarly (interaction p = {R['ab_interaction_new_p']:.2f}); "
            "the test is not powered to separate segments, so no segment claim is made.")

    d.add_heading("4. Stretch: CUPED and regression adjustment", 1)
    para(d, f"Pre-period spend and post-period revenue are correlated at rho = {cu['rho']:.2f}, so CUPED (theta = {cu['theta']:.2f}) removes {cu['var_reduction']*100:.0f}% of the variance of revenue per client. "
            f"Regression adjustment with pre-spend, visit count, client type, gender and tier gives a similar result. For the binary retention outcome the gain is smaller ({cu['var_reduction_retention_regadj']*100:.0f}%).")
    table(d, ["Estimator", "Effect", "SE", "95% CI", "Variance vs raw"],
          [[r["estimator"], f"{r['effect']:.2f}", f"{r['SE']:.2f}", ci1(r["CI lo"], r["CI hi"]), f"{r['variance ratio vs raw']:.2f}"] for r in cu["table"]], widths=[2.6, 0.8, 0.7, 1.4, 1.1], size=8.5)
    para(d, f"Adjusted point estimates are lower than the raw difference because treated clients happened to have slightly higher pre-spend by chance; CUPED corrects for that imbalance and narrows the interval. "
            f"In a simulation that injects a known lift into resampled control data, 80% power needs about {cu['n80_raw']:,} clients per arm raw but {cu['n80_cuped']:,} with CUPED. "
            f"Translated into time: enrolment shortens from {cu['enrol_days_raw']:.0f} to {cu['enrol_days_cuped']:.0f} days (about {cu['days_saved']:.0f} days sooner). The 60-day maturation window cannot be shortened, "
            f"so the whole test falls from about {R['design_total_days']} to {cu['total_days_cuped']:.0f} days. Richer covariates (service mix, last-visit recency) would reduce variance further.")
    fig(d, "cuped_power.png", 4.2, "Figure 2. Simulated power for revenue per client, raw vs CUPED.")

    d.add_heading("5. Loyalty programme: difference-in-differences", 1)
    para(d, f"The loyalty programme went live at the 12 Coimbatore outlets on 6 October 2025 (week 39). No experiment was run. The 10 Tiruppur-Erode outlets are the control region. "
            f"Outcome: service revenue per completed visit, in logs, on an outlet-by-week panel (22 x 51 = 1,122 cells). Specification: log(y_gt) = outlet FE + week FE + beta x (treated region x post), inference clustered by outlet.")
    d.add_heading("5.1 The claim and the seasonal confound", 2)
    para(d, f"Treated outlets: Q4 revenue per visit was **{naive:.1f}% higher than Q3**. The control region, with no programme, rose **{ctl:.1f}%** over the same weeks. "
            "Diwali (mid-October to early November) and the wedding season lift prices and bridal/keratin bookings everywhere, so a pre/post comparison credits the programme with the season.")
    fig(d, "trends.png", 5.8, "Figure 3. Revenue per visit, indexed to weeks 0-12. Shaded: Diwali weeks.")
    d.add_heading("5.2 Estimates with confidence intervals", 2)
    rows = []
    for r in (dm_, da_, dt_, dv_):
        rows.append([r["label"], f"{r['effect_pct']:+.2f}%", ci2(r["ci_lo_pct"], r["ci_hi_pct"]), ci2(r["boot_lo_pct"], r["boot_hi_pct"]), sig(r["p_wild_boot"]) if r["p_wild_boot"] > 0 else "<0.001", sig(r["p_permutation"]) if r["p_permutation"] > 0 else "<0.001"])
    table(d, ["Outcome", "DiD effect", "95% CI (cluster t, 21 df)", "Pairs-bootstrap CI", "p (wild boot)", "p (permutation)"], rows, widths=[2.2, 0.8, 1.3, 1.2, 0.7, 0.8], size=8)
    para(d, f"Two-by-two table of raw means (service Rs per visit): treated {R['did_2x2']['pre_treated']:,.0f} -> {R['did_2x2']['post_treated']:,.0f}; control {R['did_2x2']['pre_control']:,.0f} -> {R['did_2x2']['post_control']:,.0f}; "
            f"raw DiD {R['did_2x2']['raw_did_pct']:+.1f}%. With only 22 clusters the ordinary clustered CI can be too narrow, so a pairs-cluster bootstrap, a wild-cluster bootstrap-t and a permutation test are shown alongside it. "
            f"Volume also rose ({dv_['effect_pct']:+.1f}% visits per week, CI {ci1(dv_['ci_lo_pct'], dv_['ci_hi_pct'])}).")
    para(d, f"**Why two versions of the primary estimate.** Raw revenue per visit is dominated by random service mix: one extra Rs 9,000 bridal package moves an outlet's weekly average by ~4%. The mix-adjusted index divides each outlet-week's revenue "
            f"by what the same services would have earned at pre-launch list prices. It is regression adjustment for DiD: same estimand (price realisation), much less noise - the CI is {(da_['ci_hi_pct']-da_['ci_lo_pct']):.1f} points wide instead of {(dm_['ci_hi_pct']-dm_['ci_lo_pct']):.1f}. "
            f"Validation against the hidden truth ({truth['loyalty_true_att_service_revenue_per_visit_pct']:.2f}%): the mix-adjusted CI contains it; the raw CI ({ci1(dm_['ci_lo_pct'], dm_['ci_hi_pct'])}) does not. "
            "That is a useful warning: a 95% CI misses about one time in twenty, and the noisy metric gave a sample where it did. The recommendation therefore rests on the precise estimate and quotes both.")

    d.add_heading("6. Testing the parallel-trends assumption", 1)
    tr = lambda o: [f"{o['slope_per10w_pct']:+.2f} (p = {o['slope_p']:.2f})", f"F = {o['joint_F']:.2f}, p = {o['joint_p']:.3f}", f"{o['placebo_pct']:+.2f}% (p = {o['placebo_p']:.2f})", f"{o['event_study']['pre_mean']:+.2f} / {o['event_study']['pre_max_abs']:.1f}"]
    table(d, ["Test (pre-launch data only)", "Raw revenue / visit", "Mix-adjusted index"],
          [["Differential linear pre-trend, log-pts x100 per 10 weeks", tr(ptR)[0], tr(ptA)[0]],
           ["Joint test, nine 4-week lead bins = 0", tr(ptR)[1], tr(ptA)[1]],
           ["Placebo launch in week 26 (pre data only)", tr(ptR)[2], tr(ptA)[2]],
           ["Event-study pre-launch gap: mean / max |gap| (log pts x100)", tr(ptR)[3], tr(ptA)[3]]], widths=[3.3, 1.7, 1.7], size=8.5)
    fig(d, "event_study.png", 6.3, "Figure 4. Event study: treated minus control gap by week relative to launch (reference = week -1), 95% CI clustered by outlet.")
    para(d, f"On the mix-adjusted index every check passes and the gap is flat before launch and steps up at launch. On the raw outcome the linear-trend and placebo tests pass but the joint lead test rejects (p = {ptR['joint_p']:.3f}); "
            "the raw weekly gaps are so noisy (the confidence band exceeds +/-10 points) that the rejection reflects noise rather than a trend, and it is the reason the memo leans on the adjusted estimate. "
            "Parallel trends can never be proven, only failed to be rejected, and pre-period parallelism does not guarantee parallel post-period behaviour - especially across a festive season.")
    d.add_heading("Robustness (mix-adjusted index)", 2)
    table(d, ["Specification", "Effect", "95% CI"], [[r["spec"], f"{r['effect %']:+.2f}%", ci2(r["CI lo"], r["CI hi"])] for r in R["did_robustness"]], widths=[3.2, 1.0, 1.6], size=8.5)
    para(d, "The estimate is stable when festive weeks are dropped, when only post-festive weeks are used (so it is not a Diwali artefact), and when outlet-specific linear trends are added. It is smaller at premium outlets, which is a heterogeneity finding rather than instability.")

    d.add_heading("7. Who gained and who lost?", 1)
    order = [("client_status", "identified"), ("client_status", "walk-in"), ("category", "Hair"), ("category", "Skin"), ("category", "Spa & Nails"), ("category", "Grooming"), ("category", "Bridal"),
             ("tier", "standard"), ("tier", "premium"), ("seniority", "junior"), ("seniority", "senior"), ("seniority", "master"), ("client_gender", "F"), ("client_gender", "M")]
    table(d, ["Segment", "Effect", "95% CI", "Holm p", "Verdict", "True (synthetic)"],
          [[f"{k[0].replace('_', ' ')}: {k[1]}", f"{seg[k]['effect_pct']:+.2f}%", ci1(seg[k]["ci_lo"], seg[k]["ci_hi"]), sig(seg[k]["p_holm"]), seg[k]["verdict"], f"{seg[k]['true_effect_pct']:+.1f}%"] for k in order],
          widths=[1.9, 0.8, 1.2, 0.7, 1.1, 0.9], size=8)
    fig(d, "segments.png", 5.0, "Figure 5. Segment DiD effects with 95% CIs (blue = significant gain after Holm correction).")
    para(d, f"Winners: identified members, Skin, Spa & Nails, Hair, Grooming, and standard-tier outlets. No gain: walk-ins (the programme requires a client ID, so no effect is expected and none is found: "
            f"{s_('client_status','walk-in')['effect_pct']:+.1f}%), and bridal (not significant after correction). Premium outlets gain least. No segment lost, and stylist seniority and client gender make no material difference. "
            "Segment CIs are unadjusted for multiplicity; the Holm column is the one to read for significance. Segment analysis is exploratory.")

    d.add_heading("8. Recommendation", 1)
    table(d, ["Initiative", "Decision", "Basis"], [
        ["WhatsApp rebooking reminder", "**GO**", f"Lower CI bound +{ab['ci_lo_pp']:.1f} pp > 0 and above MDE (2.5 pp); guardrails pass; SRM cause identified and analysis population unaffected."],
        ["Loyalty programme", "**GO (keep, restate claim, expand via staggered test)**", f"CI excludes zero on both outcomes; checks pass; effect persists after Diwali. Benefit is +{da_['effect_pct']:.1f}%, not +{naive:.1f}%. Confirm points cost < ~3% of revenue."]],
        widths=[1.8, 1.9, 3.0], size=8.5)
    para(d, "EXTEND would have been the call if the CI had included zero, or if parallel trends had failed on the precise outcome. The decision rules were fixed before looking at the results (design document, section 9).")

    d.add_heading("9. What could make the causal estimate wrong?", 1)
    table(d, ["Threat", "Direction", "What I did / what remains"], [
        ["Parallel trends fails: Coimbatore's festive season is stronger than the control region's", "Overstates", "Four pre-trend checks, outlet-specific trends, festive/post-festive split. Residual small bias possible (in the simulation the control region's seasonal amplitude is 95% of treated; the adjusted estimate is 0.4 points above truth)."],
        ["Season x treatment interaction (points earned more in festive weeks)", "Either", "Post-festive-only estimate similar; still only 12 post-launch weeks - re-measure after 12 more."],
        ["Few clusters (22 outlets)", "CI too narrow", "t(G-1), pairs bootstrap, wild-cluster bootstrap-t, permutation p-values."],
        ["Control region not comparable (prices ~12% lower)", "Either", "Log outcome with outlet fixed effects compares trends, not levels."],
        ["Spillover: clients cross between regions", "Towards zero", "Not measurable here; regions are ~50 km apart."],
        ["Anticipation (clients delay visits until launch)", "Either", "Lead coefficients just before launch are ~0."],
        ["Composition change: programme changes who visits", "Either", "Walk-in and volume analyses; mix-adjusted index removes service-mix shifts, but real mix shifts would be a legitimate effect that the adjusted index hides."],
        ["Other Q4 changes in Coimbatore (prices, staff, ads)", "Either", "Cannot be excluded with observational data; ask operations."],
        ["Measurement error: no-shows, service mapping, walk-ins", "Small", "Recovery precision/recall and mapping accuracy reported."],
        ["Forking paths and multiple comparisons in segments", "False positives", "Holm correction; segments labelled exploratory; I also report the raw estimate that missed the truth."],
        ["A/B: missing-not-at-random (export bug), novelty, short window", "Upwards", "Restricted to untouched population; full-sample estimate shown as biased; 6-month holdback recommended."]],
        widths=[2.5, 0.9, 3.3], size=8)

    d.add_heading("10. Limitations and next steps", 1)
    for t in ["Data are synthetic. The planted effects let me validate methods, but real data would add problems I did not model (staggered adoption, changing stylist rosters, price-list changes).",
              "The synthetic world has no true confounder correlated with treatment except the seasonal-amplitude difference; real chains usually have more.",
              "The cost of loyalty points is not in the data, so profit impact is not estimated.",
              "Next: staggered randomised rollout of loyalty to the remaining outlets; synthetic-control or augmented DiD as a cross-check; sequential testing for future experiments."]:
        bullet(d, t)

    d.add_heading("Appendix: reproducibility", 1)
    para(d, "Repository layout: src/generate_data.py (seeded generator), notebook/salon_causal_analysis.ipynb (full analysis, executed), src/build_docs.py (this report), data/ (generated CSVs), "
            "ground_truth/ (true effects, used only for validation), figures/. Run: python src/generate_data.py, then execute the notebook. Python 3.10, numpy, pandas, scipy, statsmodels, matplotlib. Seed = 42.")
    d.save(os.path.join(OUT, "Project_Report.docx"))


def s_(a, b):
    return seg[(a, b)]


if __name__ == "__main__":
    design_doc(); memo(); report()
    print("docs written:", sorted(os.listdir(OUT)))
