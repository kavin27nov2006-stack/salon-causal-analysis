# Salon Experiment & Causal Analysis

Design and analyse an A/B test, and measure the true impact of a business change, for a fictional 22-outlet
salon and spa chain in Coimbatore (about 305,000 appointment and sales rows, synthetic).

## Headline results
| Question | Estimate | 95% CI | Decision |
|---|---|---|---|
| WhatsApp rebooking reminder: 60-day retention | +4.6 pp (34.9% to 39.5%) | 2.9 to 6.4 pp | GO |
| Loyalty programme: revenue per visit (DiD, mix-adjusted) | +3.4% | 2.6 to 4.1% | GO, claim restated |
| Management's claim (naive Q4 vs Q3) | +8.5%, of which ~60% was season or noise | - | - |

## Deliverables
| File | What |
|---|---|
| `docs/Experiment_Design_Document.docx` | hypothesis, metric choice, guardrails, power analysis, duration, decision rules |
| `notebook/salon_causal_analysis.ipynb` | executed analysis: cleaning, SRM, balance, t-test and bootstrap, CUPED, DiD, parallel trends, segments |
| `docs/Decision_Memo.docx` | one-page memo |
| `docs/Project_Report.docx` | full report (the file to upload) |

## Reproduce
```
pip install -r requirements.txt
python src/generate_data.py          # seeded (42); writes data/ and ground_truth/
python src/build_notebook.py         # executes notebook/analysis_source.py -> .ipynb, writes results.json and figures/
python src/build_docs.py             # builds the three Word files from results.json
```

## Layout
- `src/generate_data.py` seeded generator with planted problems (no-shows logged as cancellations, 50 service spellings, walk-ins without IDs, a sample-ratio mismatch, a seasonal confound).
- `data/` generated CSVs. `ground_truth/` true effects, used only to validate cleaning and estimators.
- `notebook/analysis_source.py` notebook source (cell-delimited); `src/build_notebook.py` converts and runs it.

## Method notes
- Retention analysis excludes walk-ins; revenue analysis keeps them.
- DiD: two-way fixed effects on an outlet-by-week panel (22 x 51), outlet-clustered inference with t(G-1), pairs-cluster bootstrap, wild-cluster bootstrap-t and permutation p-values.
- The raw DiD CI (3.3 to 7.3%) misses the synthetic truth (2.9%); the mix-adjusted CI (2.6 to 4.1%) covers it. Both are reported.
