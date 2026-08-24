-- Licensed-source query specification for the reproducibility pipeline.
-- Replace `sci`.`jcr_sample_flat` only with a lawfully accessible equivalent.
-- Credentials are never stored in this repository.
SELECT
    id,
    query_name,
    title,
    issn,
    eissn,
    edition,
    category,
    languages,
    region,
    first_electronic_year,
    publisher,
    publication_frequency,
    year,
    total_citations,
    jif,
    jif_wo_self,
    five_year_if,
    immediacy_index,
    citable_items,
    pct_articles_in_citable,
    avg_jif_percentile,
    source_url,
    updated_at
FROM `sci`.`jcr_sample_flat`;
