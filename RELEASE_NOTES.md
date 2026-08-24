# v1.0.0 — Submission reproducibility package

This is the submission release for *How Predictable Are Journal-Metric Rank Changes? Early Citation Momentum, Long-Window Anchoring, and Out-of-Time Validation, 2016–2025*.

Archived on Zenodo: [10.5281/zenodo.22078030](https://doi.org/10.5281/zenodo.22078030)

## Included

- complete portable Python analysis and SQL source specification;
- executable public companion notebook;
- aggregate manuscript and supplementary tables;
- PNG and PDF figure files;
- 50,900 pseudonymized locked-test predictions;
- data dictionary, cleaning rules, random seed, and pinned software environments;
- automated artifact validation and notebook smoke tests.

## Validation

- 103,670 complete prediction pairs from 20,427 journals;
- locked out-of-time test: predictor years 2022–2024;
- horizon-augmented RMSE improvement over persistence: 10.656%;
- upward/downward large-move ROC AUC: 0.753/0.792;
- all released artifact and notebook checks passed.

## Data-access boundary

The underlying Journal Citation Reports records are proprietary and are not redistributed. This release contains no raw JCR records, journal titles, ISSNs/eISSNs, source URLs, credentials, or identifier lookup keys. Journal-level test predictions use one-way pseudonymous identifiers.
