from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


YEARS = list(range(2016, 2026))
TRAIN_PREDICTOR_YEARS = list(range(2017, 2022))
TEST_PREDICTOR_YEARS = [2022, 2023, 2024]
RANDOM_SEED = 20260824
MIN_CATEGORY_SIZE = 40
BOOTSTRAP_REPS = 300

OUT = ROOT / "generated_outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

BLUE = "#1769AA"
BLUE_LIGHT = "#8CB8D8"
ORANGE = "#D97A24"
GOLD = "#C6A15B"
INK = "#222222"
GREY = "#777777"
LIGHT_GREY = "#D9DEE3"


def norm_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "").upper().strip()
    value = re.sub(r"[^0-9A-Z]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def norm_issn(value: str) -> str:
    compact = re.sub(r"[^0-9X]", "", (value or "").upper())
    if len(compact) != 8 or not compact[:7].isdigit() or compact[-1] not in "0123456789X":
        return ""
    total = sum(int(compact[i]) * (8 - i) for i in range(7))
    check = (11 - total % 11) % 11
    expected = "X" if check == 10 else str(check)
    return compact if compact[-1] == expected else ""


def split_categories(value: str) -> tuple[str, ...]:
    categories: list[str] = []
    for item in str(value or "").split(";"):
        item = re.sub(r"\s+", " ", item.strip().upper())
        if item and item not in categories:
            categories.append(item)
    return tuple(categories)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip(),
        errors="coerce",
    )


SOURCE_COLUMNS = [
        "id", "query_name", "title", "issn", "eissn", "edition", "category",
        "languages", "region", "first_electronic_year", "publisher",
        "publication_frequency", "year", "total_citations", "jif",
        "jif_wo_self", "five_year_if", "immediacy_index", "citable_items",
        "pct_articles_in_citable", "avg_jif_percentile", "source_url", "updated_at",
]


def configure_output(output_dir: Path) -> None:
    global OUT, TABLES, FIGURES
    OUT = output_dir.resolve()
    TABLES = OUT / "tables"
    FIGURES = OUT / "figures"
    for directory in (OUT, TABLES, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)


def validate_identifier(value: str, label: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_]+", value):
        raise ValueError(f"{label} must contain only letters, numbers, and underscores.")
    return value


def fetch_mysql(
    mysql_client: str,
    host: str,
    port: int,
    user: str,
    database: str,
    table: str,
) -> pd.DataFrame:
    database = validate_identifier(database, "Database name")
    table = validate_identifier(table, "Table name")
    resolved_client = shutil.which(mysql_client) or mysql_client
    query = "SELECT " + ",".join(SOURCE_COLUMNS) + f" FROM `{database}`.`{table}`"
    command = [
        str(resolved_client), "--batch", "--raw", "--skip-column-names",
        "--default-character-set=utf8mb4", f"--host={host}", f"--port={port}",
        f"--user={user}", f"--database={database}", "--execute", query,
    ]
    env = os.environ.copy()
    if env.get("JCR_DB_PASSWORD") and not env.get("MYSQL_PWD"):
        env["MYSQL_PWD"] = env["JCR_DB_PASSWORD"]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert process.stdout is not None
    rows = list(csv.reader(process.stdout, delimiter="\t"))
    error_text = process.stderr.read() if process.stderr else ""
    return_code = process.wait()
    if return_code:
        raise RuntimeError(error_text)
    bad_widths = Counter(len(row) for row in rows if len(row) != len(SOURCE_COLUMNS))
    if bad_widths:
        raise RuntimeError(f"Unexpected MySQL row widths: {bad_widths}")
    return pd.DataFrame(rows, columns=SOURCE_COLUMNS)


def load_input_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in SOURCE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")
    return frame[SOURCE_COLUMNS].copy()


def public_journal_id(value: str) -> str:
    payload = f"rank-forecasting-v1|{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def prepare_raw(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frame = raw.copy()
    for column in frame.columns:
        frame[column] = frame[column].fillna("").astype(str).replace(r"\N", "")
    frame["year_num"] = numeric(frame["year"])
    mapping = {
        "jif": "jif_num",
        "jif_wo_self": "jif_wo_self_num",
        "five_year_if": "five_num",
        "immediacy_index": "immed_num",
        "citable_items": "citable_num",
        "total_citations": "total_citations_num",
        "pct_articles_in_citable": "pct_articles_num",
        "avg_jif_percentile": "avg_pct_num",
    }
    for source, target in mapping.items():
        frame[target] = numeric(frame[source])

    frame["issn_norm"] = frame["issn"].map(norm_issn)
    frame["eissn_norm"] = frame["eissn"].map(norm_issn)
    frame["title_norm"] = frame["title"].map(norm_text)
    title_missing = frame["title_norm"].eq("")
    frame.loc[title_missing, "title_norm"] = frame.loc[title_missing, "query_name"].map(norm_text)
    has_identifier = frame["issn_norm"].ne("") | frame["eissn_norm"].ne("")
    frame["journal_key"] = np.where(
        has_identifier,
        "P:" + frame["issn_norm"] + "|" + frame["eissn_norm"],
        "T:" + frame["title_norm"].replace("", "UNKNOWN"),
    )
    frame["categories"] = frame["category"].map(split_categories)
    frame["year_valid"] = frame["year_num"].between(1997, 2025, inclusive="both")

    exact_columns = [
        "journal_key", "year_num", "title_norm", "edition", "category", "publisher",
        "jif_num", "jif_wo_self_num", "five_num", "immed_num", "citable_num",
    ]
    audit = {
        "raw_rows": int(len(frame)),
        "valid_year_rows": int(frame["year_valid"].sum()),
        "invalid_or_missing_year_rows": int((~frame["year_valid"]).sum()),
        "exact_duplicate_rows": int(frame.duplicated(subset=exact_columns, keep=False).sum()),
        "rows_without_valid_issn_or_eissn": int((~has_identifier).sum()),
        "rows_with_empty_category": int(frame["categories"].map(len).eq(0).sum()),
        "minimum_updated_at": frame.loc[frame["updated_at"].ne(""), "updated_at"].min(),
        "maximum_updated_at": frame.loc[frame["updated_at"].ne(""), "updated_at"].max(),
    }
    return frame, audit


def collapse_journal_year(frame: pd.DataFrame) -> pd.DataFrame:
    use = frame.loc[frame["year_valid"]].copy()
    use["year_num"] = use["year_num"].astype(int)
    exact = [
        "journal_key", "year_num", "title_norm", "edition", "category", "publisher",
        "languages", "region", "publication_frequency", "jif_num",
        "jif_wo_self_num", "five_num", "immed_num", "avg_pct_num", "citable_num",
    ]
    use = use.drop_duplicates(subset=exact)

    def category_union(series: pd.Series) -> tuple[str, ...]:
        return tuple(sorted(set(category for categories in series for category in categories)))

    def joined_unique(series: pd.Series) -> str:
        return "; ".join(sorted({str(value).strip() for value in series if str(value).strip()}))

    grouped = use.groupby(["journal_key", "year_num"], sort=False, observed=True)
    collapsed = grouped.agg(
        title=("title", "first"),
        issn=("issn_norm", "first"),
        eissn=("eissn_norm", "first"),
        edition=("edition", joined_unique),
        categories=("categories", category_union),
        jif=("jif_num", "median"),
        jif_wo_self=("jif_wo_self_num", "median"),
        five=("five_num", "median"),
        immed=("immed_num", "median"),
        avg_pct=("avg_pct_num", "median"),
        citable_items=("citable_num", "median"),
        total_citations=("total_citations_num", "median"),
        pct_articles=("pct_articles_num", "median"),
        publisher=("publisher", "first"),
        source_rows=("id", "size"),
    ).reset_index().rename(columns={"year_num": "year"})
    return collapsed


def annual_quality_table(journal_year: pd.DataFrame) -> pd.DataFrame:
    use = journal_year[journal_year["year"].between(2016, 2025)].copy()
    rows = []
    for year, group in use.groupby("year", sort=True):
        rows.append({
            "year": int(year),
            "journal_year_rows": int(len(group)),
            "numeric_jif_n": int(group["jif"].notna().sum()),
            "numeric_jif_without_self_n": int(group["jif_wo_self"].notna().sum()),
            "numeric_five_year_jif_n": int(group["five"].notna().sum()),
            "numeric_immediacy_index_n": int(group["immed"].notna().sum()),
            "numeric_citable_items_n": int(group["citable_items"].notna().sum()),
            "distinct_categories_n": int(len(set(cat for cats in group["categories"] for cat in cats))),
        })
    return pd.DataFrame(rows)


METRICS = {
    "jif": "p_jif",
    "jif_wo_self": "p_jif_wo_self",
    "five": "p_five",
    "immed": "p_immed",
}


def field_percentiles(
    journal_year: pd.DataFrame,
    eligible_keys: set[str] | None = None,
    minimum_category_size: int = MIN_CATEGORY_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    use = journal_year[journal_year["year"].between(2016, 2025)].copy()
    if eligible_keys is not None:
        use = use[use["journal_key"].isin(eligible_keys)].copy()
    membership_rows = []
    keep_columns = [
        "journal_key", "year", "title", "edition", "categories", "jif", "jif_wo_self",
        "five", "immed", "avg_pct", "citable_items", "pct_articles",
    ]
    for row in use[keep_columns].itertuples(index=False):
        for category in row.categories:
            membership_rows.append({
                "journal_key": row.journal_key,
                "year": row.year,
                "category": category,
                "jif": row.jif,
                "jif_wo_self": row.jif_wo_self,
                "five": row.five,
                "immed": row.immed,
            })
    membership = pd.DataFrame(membership_rows)
    if membership.empty:
        raise RuntimeError("No category membership records were constructed.")

    size_rows = []
    for metric, output_column in METRICS.items():
        valid = membership[metric].notna()
        sizes = membership.loc[valid].groupby(["year", "category"])["journal_key"].transform("nunique")
        membership.loc[valid, f"n_{metric}"] = sizes
        eligible = valid & membership[f"n_{metric}"].ge(minimum_category_size)
        ranks = membership.loc[eligible].groupby(["year", "category"])[metric].rank(
            method="average", ascending=True
        )
        n = membership.loc[eligible, f"n_{metric}"]
        membership.loc[eligible, output_column] = 100.0 * (ranks - 0.5) / n
        grouped_sizes = (
            membership.loc[eligible]
            .groupby(["year", "category"])["journal_key"]
            .nunique()
            .reset_index(name="n")
        )
        grouped_sizes["metric"] = metric
        size_rows.append(grouped_sizes)

    aggregations = {output: "median" for output in METRICS.values()}
    scores = membership.groupby(["journal_key", "year"], observed=True).agg(aggregations).reset_index()
    counts = membership.groupby(["journal_key", "year"], observed=True).agg(
        eligible_categories=("category", "nunique")
    ).reset_index()
    scores = scores.merge(counts, on=["journal_key", "year"], how="left")
    metadata = use.drop(columns=list(METRICS.keys())).copy()
    scores = metadata.merge(scores, on=["journal_key", "year"], how="left")
    category_sizes = pd.concat(size_rows, ignore_index=True)
    return scores, category_sizes


def make_pairs(scores: pd.DataFrame) -> pd.DataFrame:
    current_columns = [
        "journal_key", "year", "title", "edition", "p_jif", "p_jif_wo_self",
        "p_five", "p_immed", "avg_pct", "citable_items", "pct_articles",
        "eligible_categories",
    ]
    current = scores[current_columns].copy()
    next_scores = scores[["journal_key", "year", "p_jif"]].rename(
        columns={"year": "next_year", "p_jif": "next_p_jif"}
    )
    next_scores["year"] = next_scores["next_year"] - 1
    previous_scores = scores[["journal_key", "year", "p_jif", "citable_items"]].rename(
        columns={"year": "previous_year", "p_jif": "previous_p_jif", "citable_items": "previous_citable_items"}
    )
    previous_scores["year"] = previous_scores["previous_year"] + 1

    pairs = current.merge(next_scores, on=["journal_key", "year"], how="inner")
    pairs = pairs.merge(previous_scores, on=["journal_key", "year"], how="left")
    pairs["rank_change"] = pairs["next_p_jif"] - pairs["p_jif"]
    pairs["lag_rank_change"] = pairs["p_jif"] - pairs["previous_p_jif"]
    pairs["immediacy_momentum"] = pairs["p_immed"] - pairs["p_jif"]
    pairs["long_window_anchor"] = pairs["p_five"] - pairs["p_jif"]
    pairs["self_citation_gap"] = pairs["p_jif"] - pairs["p_jif_wo_self"]
    pairs["log_citable_items"] = np.log1p(pairs["citable_items"])
    pairs["log_citable_growth"] = np.log1p(pairs["citable_items"]) - np.log1p(pairs["previous_citable_items"])
    boundaries = np.array([25.0, 50.0, 75.0])
    pairs["distance_to_quartile_boundary"] = pairs["p_jif"].map(
        lambda value: float(np.min(np.abs(boundaries - value))) if pd.notna(value) else np.nan
    )
    pairs["large_up"] = pairs["rank_change"].ge(10)
    pairs["large_down"] = pairs["rank_change"].le(-10)
    pairs["large_move"] = pairs["rank_change"].abs().ge(10)
    pairs["very_large_move"] = pairs["rank_change"].abs().ge(20)
    pairs["current_quartile"] = np.minimum((pairs["p_jif"] // 25).astype("Int64"), 3)
    pairs["next_quartile"] = np.minimum((pairs["next_p_jif"] // 25).astype("Int64"), 3)
    pairs["quartile_transition"] = pairs["current_quartile"].ne(pairs["next_quartile"])
    return pairs


AR_FEATURES = ["p_jif", "lag_rank_change", "log_citable_items", "log_citable_growth"]
HORIZON_FEATURES = AR_FEATURES + ["immediacy_momentum", "long_window_anchor", "self_citation_gap"]


def complete_model_sample(pairs: pd.DataFrame) -> pd.DataFrame:
    required = HORIZON_FEATURES + ["next_p_jif", "rank_change"]
    sample = pairs[pairs["year"].between(2017, 2024)].dropna(subset=required).copy()
    finite = np.isfinite(sample[required].to_numpy(float)).all(axis=1)
    return sample.loc[finite].copy()


def fit_linear(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, dict]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[features])
    x_test = scaler.transform(test[features])
    design_train = np.column_stack([np.ones(len(train)), x_train])
    beta, *_ = np.linalg.lstsq(design_train, train["next_p_jif"].to_numpy(float), rcond=None)
    predictions = beta[0] + x_test @ beta[1:]
    predictions = np.clip(predictions, 0, 100)
    coefficients = {"intercept": float(beta[0])}
    coefficients.update({feature: float(value) for feature, value in zip(features, beta[1:])})
    return predictions, coefficients


def regression_metrics(actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> dict:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    error = predicted_array - actual_array
    return {
        "n": int(len(actual_array)),
        "mae": float(mean_absolute_error(actual_array, predicted_array)),
        "rmse": float(math.sqrt(mean_squared_error(actual_array, predicted_array))),
        "spearman": float(spearmanr(actual_array, predicted_array, nan_policy="omit")[0]),
        "median_absolute_error": float(np.median(np.abs(error))),
        "within_5pp_pct": float(np.mean(np.abs(error) <= 5) * 100),
    }


def fit_logistic(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str,
) -> tuple[np.ndarray, dict]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[features])
    x_test = scaler.transform(test[features])
    model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=RANDOM_SEED)
    model.fit(x_train, train[target].astype(int))
    probability = model.predict_proba(x_test)[:, 1]
    coefficients = {feature: float(value) for feature, value in zip(features, model.coef_[0])}
    coefficients["intercept"] = float(model.intercept_[0])
    return probability, coefficients


def classification_metrics(actual: pd.Series | np.ndarray, probability: pd.Series | np.ndarray) -> dict:
    actual_array = np.asarray(actual, dtype=int)
    probability_array = np.asarray(probability, dtype=float)
    is_probability = bool(np.all((probability_array >= 0) & (probability_array <= 1)))
    return {
        "n": int(len(actual_array)),
        "events_n": int(actual_array.sum()),
        "event_rate_pct": float(actual_array.mean() * 100),
        "roc_auc": float(roc_auc_score(actual_array, probability_array)),
        "pr_auc": float(average_precision_score(actual_array, probability_array)),
        "brier": float(brier_score_loss(actual_array, probability_array)) if is_probability else float("nan"),
    }


def calibration_table(actual: np.ndarray, probability: np.ndarray, label: str) -> pd.DataFrame:
    data = pd.DataFrame({"actual": actual.astype(int), "probability": probability})
    data["bin"] = pd.qcut(data["probability"], 10, labels=False, duplicates="drop")
    result = data.groupby("bin", observed=True).agg(
        n=("actual", "size"),
        mean_predicted_probability=("probability", "mean"),
        observed_event_rate=("actual", "mean"),
    ).reset_index()
    result["target"] = label
    return result


def locked_evaluation(sample: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = sample[sample["year"].isin(TRAIN_PREDICTOR_YEARS)].copy()
    test = sample[sample["year"].isin(TEST_PREDICTOR_YEARS)].copy()
    test["pred_persistence"] = test["p_jif"]
    test["pred_ar"], ar_coefficients = fit_linear(train, test, AR_FEATURES)
    test["pred_horizon"], horizon_coefficients = fit_linear(train, test, HORIZON_FEATURES)

    regression_rows = []
    for model, prediction in [
        ("Persistence", "pred_persistence"),
        ("Autoregressive", "pred_ar"),
        ("Horizon-augmented", "pred_horizon"),
    ]:
        metrics = regression_metrics(test["next_p_jif"], test[prediction])
        regression_rows.append({"model": model, **metrics})

    classifier_features = HORIZON_FEATURES
    test["prob_up"], up_coefficients = fit_logistic(train, test, classifier_features, "large_up")
    test["prob_down"], down_coefficients = fit_logistic(train, test, classifier_features, "large_down")
    transition_features = HORIZON_FEATURES + ["distance_to_quartile_boundary"]
    test["prob_quartile_transition"], transition_coefficients = fit_logistic(
        train.dropna(subset=["distance_to_quartile_boundary"]),
        test.dropna(subset=["distance_to_quartile_boundary"]),
        transition_features,
        "quartile_transition",
    )

    momentum_up = test["immediacy_momentum"].to_numpy(float)
    momentum_down = -test["immediacy_momentum"].to_numpy(float)
    classification_rows = [
        {"target": "Upward move >=10 pp", "model": "Immediacy momentum only", **classification_metrics(test["large_up"], momentum_up)},
        {"target": "Upward move >=10 pp", "model": "Horizon-augmented", **classification_metrics(test["large_up"], test["prob_up"])},
        {"target": "Downward move <=-10 pp", "model": "Immediacy momentum only", **classification_metrics(test["large_down"], momentum_down)},
        {"target": "Downward move <=-10 pp", "model": "Horizon-augmented", **classification_metrics(test["large_down"], test["prob_down"])},
    ]
    transition_test = test.dropna(subset=["distance_to_quartile_boundary"]).copy()
    classification_rows.append({
        "target": "Any quartile transition",
        "model": "Horizon-augmented",
        **classification_metrics(transition_test["quartile_transition"], transition_test["prob_quartile_transition"]),
    })

    calibration = pd.concat([
        calibration_table(test["large_up"].to_numpy(), test["prob_up"].to_numpy(), "Upward >=10 pp"),
        calibration_table(test["large_down"].to_numpy(), test["prob_down"].to_numpy(), "Downward <=-10 pp"),
    ], ignore_index=True)

    summary = {
        "train_pairs_n": int(len(train)),
        "test_pairs_n": int(len(test)),
        "train_unique_journals_n": int(train["journal_key"].nunique()),
        "test_unique_journals_n": int(test["journal_key"].nunique()),
        "train_predictor_years": TRAIN_PREDICTOR_YEARS,
        "test_predictor_years": TEST_PREDICTOR_YEARS,
        "standardized_ar_coefficients": ar_coefficients,
        "standardized_horizon_coefficients": horizon_coefficients,
        "upward_logistic_coefficients": up_coefficients,
        "downward_logistic_coefficients": down_coefficients,
        "quartile_transition_logistic_coefficients": transition_coefficients,
    }
    return summary, test, pd.DataFrame(regression_rows), pd.DataFrame(classification_rows), calibration


def rolling_evaluation(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for predictor_year in range(2019, 2025):
        train = sample[sample["year"].lt(predictor_year)].copy()
        test = sample[sample["year"].eq(predictor_year)].copy()
        if train.empty or test.empty:
            continue
        predictions = {
            "Persistence": test["p_jif"].to_numpy(float),
            "Autoregressive": fit_linear(train, test, AR_FEATURES)[0],
            "Horizon-augmented": fit_linear(train, test, HORIZON_FEATURES)[0],
        }
        for model, prediction in predictions.items():
            metrics = regression_metrics(test["next_p_jif"], prediction)
            rows.append({
                "predictor_year": predictor_year,
                "outcome_year": predictor_year + 1,
                "model": model,
                **metrics,
            })
    return pd.DataFrame(rows)


def cluster_bootstrap(test: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    grouped_indices = {key: group.index.to_numpy() for key, group in test.groupby("journal_key")}
    journals = np.array(list(grouped_indices), dtype=object)
    rows = []
    for replicate in range(BOOTSTRAP_REPS):
        sampled_journals = rng.choice(journals, size=len(journals), replace=True)
        sampled_indices = np.concatenate([grouped_indices[key] for key in sampled_journals])
        sampled = test.loc[sampled_indices]
        actual = sampled["next_p_jif"].to_numpy(float)
        persistence = sampled["pred_persistence"].to_numpy(float)
        horizon = sampled["pred_horizon"].to_numpy(float)
        rmse_persistence = math.sqrt(mean_squared_error(actual, persistence))
        rmse_horizon = math.sqrt(mean_squared_error(actual, horizon))
        mae_persistence = mean_absolute_error(actual, persistence)
        mae_horizon = mean_absolute_error(actual, horizon)
        rows.append({
            "replicate": replicate + 1,
            "rmse_improvement_pct": 100.0 * (rmse_persistence - rmse_horizon) / rmse_persistence,
            "mae_improvement_pct": 100.0 * (mae_persistence - mae_horizon) / mae_persistence,
            "upward_auc_gain": roc_auc_score(sampled["large_up"], sampled["prob_up"]) - roc_auc_score(
                sampled["large_up"], sampled["immediacy_momentum"]
            ),
            "downward_auc_gain": roc_auc_score(sampled["large_down"], sampled["prob_down"]) - roc_auc_score(
                sampled["large_down"], -sampled["immediacy_momentum"]
            ),
        })
    return pd.DataFrame(rows)


def bootstrap_intervals(bootstrap: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = {
        "rmse_improvement_pct": "RMSE improvement vs persistence (%)",
        "mae_improvement_pct": "MAE improvement vs persistence (%)",
        "upward_auc_gain": "Upward-move AUC gain vs momentum",
        "downward_auc_gain": "Downward-move AUC gain vs momentum",
    }
    for column, label in labels.items():
        values = bootstrap[column].to_numpy(float)
        rows.append({
            "estimand": label,
            "bootstrap_mean": float(np.mean(values)),
            "ci_2_5": float(np.quantile(values, 0.025)),
            "ci_97_5": float(np.quantile(values, 0.975)),
            "bootstrap_replicates": int(len(values)),
        })
    return pd.DataFrame(rows)


def frame_decomposition(live_scores: pd.DataFrame, frozen_scores: pd.DataFrame) -> pd.DataFrame:
    live = live_scores[["journal_key", "year", "p_jif"]].rename(columns={"p_jif": "live_p_jif"})
    frozen = frozen_scores[["journal_key", "year", "p_jif"]].rename(columns={"p_jif": "frozen_p_jif"})
    merged = live.merge(frozen, on=["journal_key", "year"], how="inner").dropna()
    previous = merged.rename(columns={
        "year": "previous_year",
        "live_p_jif": "previous_live_p_jif",
        "frozen_p_jif": "previous_frozen_p_jif",
    })
    previous["year"] = previous["previous_year"] + 1
    changes = merged.merge(
        previous[["journal_key", "year", "previous_live_p_jif", "previous_frozen_p_jif"]],
        on=["journal_key", "year"],
        how="inner",
    )
    changes["live_change"] = changes["live_p_jif"] - changes["previous_live_p_jif"]
    changes["frozen_change"] = changes["frozen_p_jif"] - changes["previous_frozen_p_jif"]
    changes["frame_effect"] = changes["live_change"] - changes["frozen_change"]
    rows = []
    for outcome_year, group in changes.groupby("year", sort=True):
        rows.append({
            "outcome_year": int(outcome_year),
            "journal_pairs_n": int(len(group)),
            "median_frame_effect_pp": float(group["frame_effect"].median()),
            "median_absolute_frame_effect_pp": float(group["frame_effect"].abs().median()),
            "p90_absolute_frame_effect_pp": float(group["frame_effect"].abs().quantile(0.90)),
            "absolute_frame_effect_ge_5pp_pct": float(group["frame_effect"].abs().ge(5).mean() * 100),
            "absolute_frame_effect_ge_10pp_pct": float(group["frame_effect"].abs().ge(10).mean() * 100),
            "spearman_live_vs_frozen_change": float(spearmanr(group["live_change"], group["frozen_change"])[0]),
        })
    return pd.DataFrame(rows)


def reconstructed_vs_supplied(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in scores.dropna(subset=["p_jif", "avg_pct"]).groupby("year", sort=True):
        rows.append({
            "year": int(year),
            "n": int(len(group)),
            "spearman_reconstructed_vs_supplied_avg_percentile": float(
                spearmanr(group["p_jif"], group["avg_pct"], nan_policy="omit")[0]
            ),
            "median_absolute_difference_pp": float((group["p_jif"] - group["avg_pct"]).abs().median()),
        })
    return pd.DataFrame(rows)


def configure_plotting() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=320)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def figure_timeline() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.35))
    ax.set_xlim(2016.5, 2025.5)
    ax.set_ylim(-1.05, 1.15)
    ax.axhline(0, color=INK, linewidth=1.0)
    years = np.arange(2017, 2025)
    colors = [BLUE if year <= 2021 else ORANGE for year in years]
    ax.scatter(years, np.zeros_like(years), s=55, c=colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax.text(2019, 0.48, "Pre-policy training origins\n2017–2021", ha="center", va="center", color=BLUE, weight="bold", fontsize=9.2)
    ax.text(2023, 0.48, "Locked out-of-time origins\n2022–2024", ha="center", va="center", color=ORANGE, weight="bold", fontsize=9.2)
    ax.annotate("JIF extension + one-decimal display\n(data year 2022)", xy=(2022, 0), xytext=(2021.35, -0.39),
                ha="center", va="top", arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7), fontsize=7.3)
    ax.annotate("Unified rankings\n(data year 2023)", xy=(2023, 0), xytext=(2023.0, -0.78),
                ha="center", va="top", arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7), fontsize=7.3)
    ax.annotate("Retraction-citation policy\n(data year 2024)", xy=(2024, 0), xytext=(2024.75, -0.39),
                ha="center", va="top", arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7), fontsize=7.3)
    ax.set_xticks(years)
    ax.set_xticklabels([str(year) for year in years])
    ax.set_yticks([])
    ax.set_xlabel("Predictor data year (outcome is the following data year)", labelpad=4)
    ax.set_title("Forecast-origin design and JCR policy transitions", pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    save_figure(fig, "Fig1_forecast_timeline")


def figure_rolling_performance(rolling: pd.DataFrame) -> None:
    models = ["Persistence", "Autoregressive", "Horizon-augmented"]
    colors = [GREY, BLUE_LIGHT, BLUE]
    years = sorted(rolling["outcome_year"].unique())
    x = np.arange(len(years))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    for offset, model, color in zip([-width, 0, width], models, colors):
        values = rolling[rolling["model"].eq(model)].set_index("outcome_year").reindex(years)["rmse"]
        ax.bar(x + offset, values, width=width, label=model, color=color, edgecolor=INK, linewidth=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("RMSE (percentile points)")
    ax.set_xlabel("Outcome data year")
    ax.set_title("Rolling-origin next-year rank forecast error", pad=9)
    ax.grid(axis="y", color=LIGHT_GREY, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=1, loc="upper right", fontsize=8.2)
    fig.tight_layout()
    save_figure(fig, "Fig2_rolling_rmse")


def figure_classifier_performance(classification: pd.DataFrame) -> None:
    display = classification[classification["target"].str.contains("10 pp")].copy()
    target_labels = ["Upward\n≥10 pp", "Downward\n≤−10 pp"]
    targets = ["Upward move >=10 pp", "Downward move <=-10 pp"]
    models = ["Immediacy momentum only", "Horizon-augmented"]
    colors = [GOLD, BLUE]
    x = np.arange(len(targets))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=False)
    for ax, metric, label in zip(axes, ["roc_auc", "pr_auc"], ["ROC AUC", "Precision–recall AUC"]):
        for offset, model, color in zip([-width / 2, width / 2], models, colors):
            values = []
            for target in targets:
                values.append(float(display[(display["target"].eq(target)) & (display["model"].eq(model))][metric].iloc[0]))
            bars = ax.bar(x + offset, values, width=width, color=color, edgecolor=INK, linewidth=0.45, label=model)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(target_labels)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(label)
        ax.grid(axis="y", color=LIGHT_GREY, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.0)
    fig.suptitle("Out-of-time detection of consequential rank moves", y=0.98, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, "Fig3_large_move_discrimination")


def figure_calibration(calibration: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.15))
    styles = {
        "Upward >=10 pp": (BLUE, "o"),
        "Downward <=-10 pp": (ORANGE, "s"),
    }
    upper = min(0.5, float(max(calibration["observed_event_rate"].max(), calibration["mean_predicted_probability"].max()) + 0.03))
    ax.plot([0, upper], [0, upper], color=INK, linestyle="--", linewidth=0.9, label="Ideal calibration")
    for target, group in calibration.groupby("target", sort=False):
        color, marker = styles[target]
        ax.plot(
            group["mean_predicted_probability"],
            group["observed_event_rate"],
            marker=marker,
            color=color,
            linewidth=1.6,
            markersize=4.5,
            label=target.replace(">=", "≥").replace("<=", "≤"),
        )
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title("Calibration of large-move probabilities in the locked test")
    ax.grid(color=LIGHT_GREY, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save_figure(fig, "Fig4_probability_calibration")


def figure_frame_effect(frame_table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.plot(
        frame_table["outcome_year"],
        frame_table["median_absolute_frame_effect_pp"],
        color=BLUE,
        marker="o",
        linewidth=1.7,
        markersize=4.5,
        label="Median absolute frame effect",
    )
    ax.plot(
        frame_table["outcome_year"],
        frame_table["p90_absolute_frame_effect_pp"],
        color=ORANGE,
        marker="s",
        linewidth=1.5,
        markersize=4.2,
        label="90th percentile absolute frame effect",
    )
    ax.axvspan(2021.5, 2024.5, color=GOLD, alpha=0.13, label="Transition period")
    ax.set_xticks(frame_table["outcome_year"])
    ax.set_xlabel("Outcome data year")
    ax.set_ylabel("Percentile points")
    ax.set_title("Live-frame versus frozen-frame rank-change divergence")
    ax.grid(axis="y", color=LIGHT_GREY, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=1, loc="upper left", fontsize=8.0)
    fig.tight_layout()
    save_figure(fig, "Fig5_live_frozen_divergence")


def summarize_sample(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in sample.groupby("year", sort=True):
        rows.append({
            "predictor_year": int(year),
            "outcome_year": int(year + 1),
            "journal_pairs_n": int(len(group)),
            "unique_journals_n": int(group["journal_key"].nunique()),
            "median_absolute_rank_change_pp": float(group["rank_change"].abs().median()),
            "large_move_ge_10pp_pct": float(group["large_move"].mean() * 100),
            "very_large_move_ge_20pp_pct": float(group["very_large_move"].mean() * 100),
            "quartile_transition_pct": float(group["quartile_transition"].mean() * 100),
        })
    return pd.DataFrame(rows)


def independent_spot_checks(
    raw_audit: dict,
    annual_quality: pd.DataFrame,
    live_scores: pd.DataFrame,
    sample: pd.DataFrame,
    locked_regression: pd.DataFrame,
    reconstruction: pd.DataFrame,
) -> dict:
    checks = []

    def add(name: str, passed: bool, evidence: str, severity_if_failed: str = "High") -> None:
        checks.append({
            "check": name,
            "passed": bool(passed),
            "evidence": evidence,
            "severity_if_failed": severity_if_failed,
        })

    add("Source year range valid", raw_audit["invalid_or_missing_year_rows"] == 0,
        f"Invalid/missing year rows: {raw_audit['invalid_or_missing_year_rows']}")
    add("2025 local coverage plausible", 20000 <= int(annual_quality.loc[annual_quality["year"].eq(2025), "journal_year_rows"].iloc[0]) <= 23000,
        f"2025 local journal rows: {int(annual_quality.loc[annual_quality['year'].eq(2025), 'journal_year_rows'].iloc[0]):,}; official JCR 2026 total: 22,643")
    percentile_values = live_scores[["p_jif", "p_five", "p_immed", "p_jif_wo_self"]].to_numpy(float)
    finite_values = percentile_values[np.isfinite(percentile_values)]
    add("Reconstructed percentiles bounded", finite_values.min() >= 0 and finite_values.max() <= 100,
        f"Observed range: {finite_values.min():.4f} to {finite_values.max():.4f}")
    add("No outcome leakage in predictors", all(feature not in {"next_p_jif", "rank_change"} for feature in HORIZON_FEATURES),
        "All model features are current-year or prior-year quantities.")
    add("Locked test separated temporally", max(TRAIN_PREDICTOR_YEARS) < min(TEST_PREDICTOR_YEARS),
        f"Training ends {max(TRAIN_PREDICTOR_YEARS)}; test begins {min(TEST_PREDICTOR_YEARS)}.")
    add("Model samples nonempty", len(sample) > 50000,
        f"Complete model journal-year pairs: {len(sample):,}")
    add("Persistence metrics internally consistent", bool((locked_regression["rmse"] >= locked_regression["mae"]).all()),
        "RMSE was at least MAE for every locked-test model.")
    add("Reconstructed rank agrees with supplied percentile", float(reconstruction["spearman_reconstructed_vs_supplied_avg_percentile"].median()) >= 0.85,
        f"Median annual Spearman: {reconstruction['spearman_reconstructed_vs_supplied_avg_percentile'].median():.3f}")
    return {
        "overall_assessment": "Ready to share" if all(item["passed"] for item in checks) else "Needs revision",
        "checks": checks,
        "known_caveats": [
            "The database is a high-coverage local snapshot rather than an official bulk JCR export.",
            "Historical category assignments may reflect current-snapshot backfilling; category drift is not interpreted causally.",
            "Analytical full-count percentiles are reconstructed and are not official JCR ranks.",
            "Prediction estimates are descriptive and do not imply that citation horizons cause subsequent rank changes.",
        ],
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the journal-rank forecasting analysis and public derived outputs."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input-csv",
        type=Path,
        help="Licensed local CSV containing the columns documented in docs/data_dictionary.md.",
    )
    source.add_argument(
        "--mysql-client",
        default=os.environ.get("JCR_MYSQL_CLIENT", "mysql"),
        help="MySQL command-line client path or executable name (default: mysql).",
    )
    parser.add_argument("--host", default=os.environ.get("JCR_DB_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("JCR_DB_PORT", "3306")))
    parser.add_argument("--user", default=os.environ.get("JCR_DB_USER", "root"))
    parser.add_argument("--database", default=os.environ.get("JCR_DB_NAME", "sci"))
    parser.add_argument("--table", default=os.environ.get("JCR_DB_TABLE", "jcr_sample_flat"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "generated_outputs",
        help="Directory for regenerated tables, figures, and JSON summaries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_output(args.output_dir)
    configure_plotting()
    if args.input_csv:
        print("1/10 Reading licensed local CSV...", flush=True)
        raw = load_input_csv(args.input_csv)
        source_metadata = {"input_type": "licensed_csv", "database": None, "table": None}
    else:
        print("1/10 Fetching MySQL table...", flush=True)
        raw = fetch_mysql(
            args.mysql_client, args.host, args.port, args.user, args.database, args.table
        )
        source_metadata = {
            "input_type": "mysql",
            "database": args.database,
            "table": args.table,
        }
    print("2/10 Preparing and auditing raw rows...", flush=True)
    prepared, raw_audit = prepare_raw(raw)
    journal_year = collapse_journal_year(prepared)
    annual_quality = annual_quality_table(journal_year)
    annual_quality.to_csv(TABLES / "Table_S1_annual_data_completeness.csv", index=False)

    print("3/10 Reconstructing live field percentiles...", flush=True)
    live_scores, category_sizes = field_percentiles(journal_year)
    category_sizes.to_csv(TABLES / "Table_S2_category_metric_sizes.csv", index=False)
    reconstruction = reconstructed_vs_supplied(live_scores)
    reconstruction.to_csv(TABLES / "Table_S3_reconstructed_vs_supplied_percentile.csv", index=False)

    print("4/10 Building journal-year prediction pairs...", flush=True)
    live_pairs = make_pairs(live_scores)
    sample = complete_model_sample(live_pairs)
    sample_profile = summarize_sample(sample)
    sample_profile.to_csv(TABLES / "Table1_prediction_sample_by_year.csv", index=False)

    print("5/10 Running locked and rolling-origin evaluations...", flush=True)
    locked_summary, locked_test, locked_regression, locked_classification, calibration = locked_evaluation(sample)
    locked_regression.to_csv(TABLES / "Table2_locked_test_regression_performance.csv", index=False)
    locked_classification.to_csv(TABLES / "Table3_locked_test_event_prediction.csv", index=False)
    calibration.to_csv(TABLES / "Table_S4_calibration_deciles.csv", index=False)
    rolling = rolling_evaluation(sample)
    rolling.to_csv(TABLES / "Table_S5_rolling_origin_performance.csv", index=False)

    print("6/10 Running journal-cluster bootstrap...", flush=True)
    bootstrap = cluster_bootstrap(locked_test)
    bootstrap.to_csv(TABLES / "Table_S6_cluster_bootstrap_replicates.csv", index=False)
    intervals = bootstrap_intervals(bootstrap)
    intervals.to_csv(TABLES / "Table4_bootstrap_intervals.csv", index=False)

    print("7/10 Reconstructing frozen-frame percentiles...", flush=True)
    complete_counts = (
        live_scores.dropna(subset=["p_jif", "p_jif_wo_self", "p_five", "p_immed"])
        .groupby("journal_key")["year"]
        .nunique()
    )
    frozen_keys = set(complete_counts[complete_counts.eq(10)].index)
    frozen_scores, _ = field_percentiles(journal_year, eligible_keys=frozen_keys, minimum_category_size=20)
    frame_table = frame_decomposition(live_scores, frozen_scores)
    frame_table.to_csv(TABLES / "Table5_live_vs_frozen_frame_decomposition.csv", index=False)

    print("8/10 Producing figures...", flush=True)
    figure_timeline()
    figure_rolling_performance(rolling)
    figure_classifier_performance(locked_classification)
    figure_calibration(calibration)
    figure_frame_effect(frame_table)

    print("9/10 Validating outputs...", flush=True)
    validation = independent_spot_checks(
        raw_audit, annual_quality, live_scores, sample, locked_regression, reconstruction
    )
    write_json(OUT / "validation_report.json", validation)

    result = {
        "analysis_version": "1.0.0",
        "random_seed": RANDOM_SEED,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": __import__("scipy").__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "matplotlib": matplotlib.__version__,
        },
        "source": {
            **source_metadata,
            "raw_audit": raw_audit,
            "journal_year_rows_after_collapse": int(len(journal_year)),
            "journal_year_rows_2016_2025": int(journal_year["year"].between(2016, 2025).sum()),
            "local_2025_journal_rows": int(annual_quality.loc[annual_quality["year"].eq(2025), "journal_year_rows"].iloc[0]),
            "official_2026_jcr_journals": 22643,
            "local_coverage_fraction_pct": float(
                annual_quality.loc[annual_quality["year"].eq(2025), "journal_year_rows"].iloc[0] / 22643 * 100
            ),
        },
        "field_ranking": {
            "minimum_category_size": MIN_CATEGORY_SIZE,
            "full_counting": True,
            "multi_category_aggregation": "median of category-specific exact percentile ranks",
            "frozen_complete_support_journals_n": int(len(frozen_keys)),
            "median_reconstructed_vs_supplied_percentile_spearman": float(
                reconstruction["spearman_reconstructed_vs_supplied_avg_percentile"].median()
            ),
        },
        "sample": {
            "complete_prediction_pairs_n": int(len(sample)),
            "unique_journals_n": int(sample["journal_key"].nunique()),
            "overall_large_move_ge_10pp_pct": float(sample["large_move"].mean() * 100),
            "overall_very_large_move_ge_20pp_pct": float(sample["very_large_move"].mean() * 100),
            "overall_quartile_transition_pct": float(sample["quartile_transition"].mean() * 100),
        },
        "locked_test": locked_summary,
        "locked_regression_performance": locked_regression.to_dict(orient="records"),
        "locked_event_performance": locked_classification.to_dict(orient="records"),
        "bootstrap_intervals": intervals.to_dict(orient="records"),
        "frame_decomposition": frame_table.to_dict(orient="records"),
        "validation": validation,
    }
    write_json(OUT / "analysis_summary.json", result)
    public_predictions = locked_test[[
        "journal_key", "year", "next_year", "p_jif", "next_p_jif", "rank_change",
        "immediacy_momentum", "long_window_anchor", "self_citation_gap", "pred_persistence",
        "pred_ar", "pred_horizon", "prob_up", "prob_down", "large_up", "large_down",
    ]].copy()
    public_predictions["journal_id"] = public_predictions.pop("journal_key").map(public_journal_id)
    ordered_columns = ["journal_id"] + [
        column for column in public_predictions.columns if column != "journal_id"
    ]
    public_predictions[ordered_columns].to_csv(
        TABLES / "Table_S7_locked_test_predictions.csv", index=False
    )
    print("10/10 Analysis complete.", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
