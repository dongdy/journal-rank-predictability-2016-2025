# How Predictable Are Journal-Metric Rank Changes?

This repository is the reproducibility package for:

> Dian-Yong Dong. *How Predictable Are Journal-Metric Rank Changes? Early Citation Momentum, Long-Window Anchoring, and Out-of-Time Validation, 2016–2025.* Manuscript prepared for **Quantitative Science Studies**.

Version: **1.0.0**

Random seed: **20260824**

Archived release: **[Zenodo 10.5281/zenodo.22078030](https://doi.org/10.5281/zenodo.22078030)**

## What is included

- `src/analysis.py`: complete cleaning, percentile reconstruction, modelling, bootstrap, validation, and figure code;
- `run_reproduction.py`: portable command-line entry point;
- `sql/source_query.sql`: source schema/query specification;
- `notebooks/rank_forecasting_companion.ipynb`: executable audit notebook for the public outputs;
- `reference_outputs/`: aggregate tables, figures, validation report, and pseudonymized locked-test predictions used in the manuscript;
- `docs/data_dictionary.md`: input and public-output definitions;
- `docs/cleaning_and_analysis_rules.md`: sample construction and modelling decisions;
- `tests/validate_reference_outputs.py`: automated checks for the released artifacts;
- `environment.yml` and `requirements.txt`: software environment specifications.

## Data-access boundary

The underlying Journal Citation Reports records are proprietary and cannot be redistributed. This archive therefore contains no raw JCR records, journal titles, ISSNs/eISSNs, access credentials, or database dumps. `Table_S7_locked_test_predictions.csv` uses a deterministic one-way hash to create `journal_id`; it cannot be joined to the licensed source without the unreleased identifier key.

Researchers with lawful access to equivalent source fields can reproduce the analysis from a local CSV or MySQL table. The analysis produces only derived aggregate outputs and pseudonymized predictions.

## Reproduce from a licensed CSV

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_reproduction.py --input-csv C:\path\to\licensed_jcr_extract.csv
python tests\validate_reference_outputs.py --candidate generated_outputs
```

The CSV must include the columns listed in `docs/data_dictionary.md`. Source values are read as text and standardized inside the pipeline.

## Reproduce from MySQL

Set the password only in the local process environment; do not place it in a script or commit it.

```powershell
$env:JCR_DB_PASSWORD = Read-Host "MySQL password"
python run_reproduction.py --mysql-client mysql --host localhost --port 3306 --user root --database sci --table jcr_sample_flat
python tests\validate_reference_outputs.py --candidate generated_outputs
Remove-Item Env:JCR_DB_PASSWORD
```

The program copies `JCR_DB_PASSWORD` to `MYSQL_PWD` only for the child MySQL process. Database and table identifiers are validated before the query is built.

## Audit the public release without licensed data

```powershell
jupyter lab notebooks\rank_forecasting_companion.ipynb
python tests\validate_reference_outputs.py --candidate reference_outputs
```

The notebook reads only committed public outputs and recomputes the headline comparisons and assertions.

## Expected headline checks

- 103,670 complete journal-year prediction pairs from 20,427 journals;
- locked training predictor years 2017–2021 and test predictor years 2022–2024;
- the horizon-augmented model improves locked-test RMSE by approximately 10.7% over persistence;
- horizon-augmented ROC AUC is approximately 0.753 for upward moves and 0.792 for downward moves;
- the saved validation report has the overall assessment `Ready to share`.

Small floating-point differences may occur across BLAS implementations. The validation script uses explicit tolerances.

## License and citation

Code is licensed under the MIT License. Derived output files are shared for scholarly reproducibility with attribution requested through `CITATION.cff`. The underlying proprietary source data are not covered by this license.
