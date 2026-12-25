# SP xFP Model — Fantasy Points Projector

> **Archived model code (2026-12-06).** The SP model code now lives only in
> [PLV_Clone](https://github.com/Kejjeh/PLV_Clone) under `scripts/xfp/`, where the nightly pipeline
> builds V12 from it with the point-in-time `ip_resid` fix from this repo's audit. The scripts, tests
> and data here are the frozen V11 audit record: they still run and their tests still pass, but they
> are not developed. Change model code in PLV_Clone.

Predicts per-start ESPN fantasy points for MLB starting pitchers using
Statcast metrics + FanGraphs Pitching+ features. Built for fantasy baseball
roster management.

**Current model:** V11 (V8.5 + pitching_plus + fp_strike_pct)
Cross-year r = 0.614 (archived, 4 transitions, legacy ip_resid — not point-in-time; see audit) | 2026 YTD r = 0.511 / MAE = 3.393 FP/start
(YTD figures are *contemporaneous*: the scored 2026 starts are also in the model inputs — see
`data/research/EVAL_PROVENANCE_AUDIT.md`)

## Live Dashboard
[View the dashboards →](https://kejjeh.github.io/PLV_Clone/) (served from PLV_Clone; the old address redirects there)

## Model Summary
- ESPN scoring: `K×1 + IP×3.3 − H×1 − ER×2 − BB×1 − HBP×1`
- Non-circular constraint: no per-start K/IP/H/ER/BB/HBP as direct features
- Ridge regression with StandardScaler, 10-fold cross-validated alpha selection
- Trained on 2020-2025 SP-seasons (n=768, limited by Pitching+ availability)
- Validated via expanding-window cross-year evaluation: 4 transitions (2021→22 … 2024→25);
  V11 evaluated on the 2020-2025 slice because Pitching+ starts in 2020
- Mid-season blend (V8.1 layer): Statcast *rate* features pitch-weighted 2025+2026; xwOBA two-sample
  Bayesian; Pitching+, pitch_entropy, bb_pfxz, fp_strike_pct use the latest-available (2026 YTD) value outright
- Inputs as-of: 2026-05-04 (`SEASON_DATES[2026]`); model trained 2026-05-05

## V11 features (14 total)

| Category | Features |
|---|---|
| Plate discipline | swstr_pct, c_plus_swstr, o_swing_pct, z_swing_pct, zone_pct, fp_strike_pct |
| Contact quality | xwoba_per_pa, xwoba_x_swstr |
| Stuff | avg_velo, pitching_plus, bb_pfxz |
| Approach | pitch_entropy |
| History | ip_resid_lag1, k_pct_lag1 |

## Refresh Instructions

Historical: these steps rewrite the frozen V11 record, so each script stops unless you add `--overwrite-frozen`.

```bash
# 1. Update FanGraphs Pitching+ features (Chrome 147 + undetected-chromedriver, ~30s/year)
python scripts/pull_fg_undetected.py   # requires a visible Chrome; no scraping was run in the audit

# 2. Re-aggregate Statcast (if statcast_2026.parquet was refreshed)
python scripts/build_sp_multiyr.py

# 3. Re-blend mid-season inputs and re-project (no retraining needed)
python scripts/xfp_v11_lock.py

# 4. Commit the projections (dashboards are published from PLV_Clone, not from here)
git add data/outputs/xfp_v11_projections.csv
git commit -m "data: refresh V11 projections through $(date +%F)"
git push
```

## Audit, provenance and regression suite

```bash
pip install pandas numpy scikit-learn joblib pytest   # existing dependencies only
python -m pytest tests -q -m "not slow"               # synthetic point-in-time suite (~1.5 min)
python -m pytest tests -q -m slow                     # frozen real-data guards (~1 min)
python scripts/xfp_audit.py                           # data/research/audit/xfp_eval_audit.{json,md}
python scripts/xfp_provenance.py                      # data/outputs/xfp_v11_provenance.{json,html}
```

- `data/research/EVAL_PROVENANCE_AUDIT.md` — findings, reproduction tables, data-availability limits
- `data/research/audit/xfp_eval_audit.md` — generated numbers (regenerate with the command above)
- `data/outputs/xfp_v11_provenance.{json,html}` — source / model / as-of panel (embedded by `xfp_v11_lock.build_dashboard`)
- Not reproducible from this repo: `fp_strike_2015_2026.csv` (14th V11 feature) and the raw Statcast
  parquet caches are absent, so V11 cannot be retrained or re-projected here. See the audit doc.
- `docs/` holds redirect stubs to the PLV_Clone site; the dashboards are no longer published from here.

## Research Docs
- `data/research/CLAUDE_CODE_HANDOFF.md` — full technical context for AI sessions
- `data/research/xfp_model_research.md` — version history, methodology, results
- `data/research/feature_search_log.csv` — complete experiment log
- `data/research/formula_sensitivity.csv` — score formula variants tested
- `data/research/rolling_ip_predictor_analysis.csv` — IP trend predictor analysis

## Version History
V8 (4-feat core, r=0.558) → V8.5 (+pfxz family, r=0.600) →
**V11 (+pitching_plus + fp_strike_pct, r=0.614)** [CURRENT PRODUCTION]

Negative results documented (and not shipped):
- V9: IP decomposition (compound errors from 6 component models)
- V10: Marcel weighting / archetype submodels / BaseRuns (all underperformed)
- V12: Residual correction (era-subset k_bias regression)

See `data/research/xfp_model_research.md` for the full lineage.

## License
Personal-use research project. Not affiliated with MLB, FanGraphs, or any
fantasy platform.
