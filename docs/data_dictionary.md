# Data dictionary

## Licensed input fields

The pipeline expects the following fields. They may be supplied by `--input-csv` or by the table named with `--database` and `--table`.

| Field | Type read by pipeline | Use |
|---|---|---|
| `id` | text | Source-row audit only |
| `query_name` | text | Fallback normalized title when `title` is empty |
| `title` | text | Source matching and deduplication; never released |
| `issn`, `eissn` | text | Checksum-validated stable journal key; never released |
| `edition` | text | Edition metadata and sensitivity descriptions |
| `category` | semicolon-delimited text | Full-count category membership |
| `languages`, `region`, `publisher`, `publication_frequency` | text | Source metadata and deduplication |
| `first_electronic_year` | text/numeric | Source metadata |
| `year` | integer-like text | JCR data year |
| `total_citations` | numeric-like text | Descriptive source field |
| `jif` | numeric-like text | Primary annual impact metric |
| `jif_wo_self` | numeric-like text | Impact factor excluding self-citations |
| `five_year_if` | numeric-like text | Five-year impact factor |
| `immediacy_index` | numeric-like text | Early citation momentum input |
| `citable_items` | numeric-like text | Size and growth controls |
| `pct_articles_in_citable` | numeric-like text | Source audit field |
| `avg_jif_percentile` | numeric-like text | Independent reconstruction check |
| `source_url` | text | Provenance audit only; never released |
| `updated_at` | datetime-like text | Source snapshot audit |

Commas and percent signs are stripped from numeric-like fields. MySQL `NULL` markers, missing values, invalid years, and invalid ISSNs are handled explicitly in `src/analysis.py`.

## Public derived outputs

`reference_outputs/tables` contains five manuscript tables and seven supplementary tables. Table S7 contains one row per locked-test prediction and uses these fields:

| Field | Definition |
|---|---|
| `journal_id` | First 16 hexadecimal characters of SHA-256 over a fixed study namespace and the unreleased normalized journal key |
| `year`, `next_year` | Predictor and outcome JCR data years |
| `p_jif`, `next_p_jif` | Reconstructed current- and next-year field percentiles |
| `rank_change` | `next_p_jif - p_jif` |
| `immediacy_momentum` | Current-year immediacy percentile minus current-year JIF percentile |
| `long_window_anchor` | Current-year five-year-JIF percentile minus current-year JIF percentile |
| `self_citation_gap` | Current-year JIF percentile minus no-self-citation JIF percentile |
| `pred_persistence`, `pred_ar`, `pred_horizon` | Locked-test predictions from the three regression models |
| `prob_up`, `prob_down` | Locked-test probabilities for changes of at least +10 and at most -10 percentile points |
| `large_up`, `large_down` | Observed binary large-move outcomes |

No public file contains the mapping from `journal_id` to title, ISSN, eISSN, or source-row identifier.
