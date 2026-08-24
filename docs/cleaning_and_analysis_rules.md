# Cleaning and analysis rules

1. Normalize Unicode and whitespace; parse numeric-like strings after removing commas and percent signs.
2. Validate ISSN/eISSN check digits. Construct an internal stable key from valid identifiers; fall back to a normalized title only when neither identifier is valid.
3. Retain valid source years 1997–2025, remove exact duplicate observations, and collapse residual duplicates to one journal-year record.
4. Restrict the predictive study to 2016–2025. A record at year *t* predicts the field percentile at *t+1*.
5. Reconstruct category-specific percentile ranks separately by data year and indicator. Categories must have at least 40 eligible journals for the main live-frame analysis.
6. Use full counting for multi-category journals, then assign the journal-year median of its eligible category-specific percentile ranks.
7. Define early citation momentum as immediacy-index percentile minus current JIF percentile; long-window anchoring as five-year-JIF percentile minus current JIF percentile; and self-citation gap as current JIF percentile minus JIF-excluding-self-citations percentile.
8. Define practically consequential moves before estimation: at least 10 percentile points upward or downward; report 20-point moves and quartile transitions descriptively.
9. Train locked models on predictor years 2017–2021 and evaluate once on 2022–2024. Rolling-origin evaluations are secondary temporal checks.
10. Compare persistence, autoregressive, and horizon-augmented linear predictions using MAE, RMSE, and Spearman correlation. Compare large-move logistic models using ROC AUC, average precision, Brier score, and calibration deciles.
11. Standardize model features using training-period means and standard deviations only. Do not use next-year outcomes in any predictor.
12. Quantify uncertainty with 300 journal-cluster bootstrap replicates using random seed 20260824.
13. Recompute frozen-frame ranks among journals with complete four-indicator support in all ten study years; compare them with live-frame ranks to isolate changes in the competitive set descriptively.
14. Interpret associations and forecast performance descriptively. Do not claim that horizon indicators or database expansion cause journal-rank changes.

The exact implementation, model formulas, plotting code, and validation rules are in `src/analysis.py`.
