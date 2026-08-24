"""Build the clean public companion notebook using only the standard library."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": [
            markdown(
                "# Journal-metric rank predictability: public reproducibility companion\n\n"
                "This notebook audits the released aggregate results and pseudonymized locked-test predictions. "
                "It does not require or expose proprietary Journal Citation Reports records."
            ),
            markdown(
                "## Design\n\nPredictor years 2017–2021 form the locked training period and 2022–2024 form "
                "the out-of-time test. The analysis compares persistence, an autoregressive specification, and a "
                "horizon-augmented model. All interpretation is predictive and descriptive, not causal."
            ),
            code(
                "from pathlib import Path\nimport json\nimport pandas as pd\n"
                "from IPython.display import display, Image\n\n"
                "cwd = Path.cwd().resolve()\nROOT = cwd.parent if cwd.name == 'notebooks' else cwd\n"
                "OUT = ROOT / 'reference_outputs'\nTABLES = OUT / 'tables'\nFIGURES = OUT / 'figures'\n"
                "summary = json.loads((OUT / 'analysis_summary.json').read_text(encoding='utf-8'))\n"
                "validation = json.loads((OUT / 'validation_report.json').read_text(encoding='utf-8'))\n"
                "assert validation['overall_assessment'] == 'Ready to share'\n"
                "{'analysis_version': summary['analysis_version'], 'validation': validation['overall_assessment']}"
            ),
            markdown("## Data completeness and prediction sample"),
            code(
                "annual = pd.read_csv(TABLES / 'Table_S1_annual_data_completeness.csv')\n"
                "sample = pd.read_csv(TABLES / 'Table1_prediction_sample_by_year.csv')\n"
                "display(annual)\ndisplay(sample)"
            ),
            markdown("## Locked out-of-time performance"),
            code(
                "regression = pd.read_csv(TABLES / 'Table2_locked_test_regression_performance.csv')\n"
                "events = pd.read_csv(TABLES / 'Table3_locked_test_event_prediction.csv')\n"
                "intervals = pd.read_csv(TABLES / 'Table4_bootstrap_intervals.csv')\n"
                "display(regression.round(3))\ndisplay(events.round(3))\ndisplay(intervals.round(3))"
            ),
            code(
                "persistence_rmse = regression.loc[regression.model.eq('Persistence'), 'rmse'].iloc[0]\n"
                "horizon_rmse = regression.loc[regression.model.eq('Horizon-augmented'), 'rmse'].iloc[0]\n"
                "rmse_gain = 100 * (persistence_rmse - horizon_rmse) / persistence_rmse\n"
                "up_auc = events.query(\"target == 'Upward move >=10 pp' and model == 'Horizon-augmented'\").roc_auc.iloc[0]\n"
                "down_auc = events.query(\"target == 'Downward move <=-10 pp' and model == 'Horizon-augmented'\").roc_auc.iloc[0]\n"
                "assert 10.2 <= rmse_gain <= 11.2\nassert 0.748 <= up_auc <= 0.758\n"
                "assert 0.787 <= down_auc <= 0.797\n"
                "{'rmse_improvement_pct': rmse_gain, 'upward_auc': up_auc, 'downward_auc': down_auc}"
            ),
            markdown("## Public prediction-file privacy check"),
            code(
                "predictions = pd.read_csv(TABLES / 'Table_S7_locked_test_predictions.csv', dtype={'journal_id': str})\n"
                "forbidden = {'journal_key', 'title', 'issn', 'eissn'} & set(predictions.columns)\n"
                "assert not forbidden\nassert predictions.journal_id.str.fullmatch(r'[0-9a-f]{16}').all()\n"
                "assert len(predictions) == summary['locked_test']['test_pairs_n']\npredictions.head()"
            ),
            markdown("## Figures"),
            code(
                "display(Image(filename=str(FIGURES / 'Fig2_rolling_rmse.png'), width=850))\n"
                "display(Image(filename=str(FIGURES / 'Fig3_large_move_discrimination.png'), width=850))\n"
                "display(Image(filename=str(FIGURES / 'Fig5_live_frozen_divergence.png'), width=850))"
            ),
            markdown(
                "## Interpretation\n\nPersistence is a strong baseline, but early- and long-window signals improve "
                "tail-sensitive prediction. The practical gain is clearest for identifying consequential movers. "
                "The competitive set is part of the prediction target: coverage expansion can move live-frame ranks "
                "even when incumbent values are unchanged."
            ),
        ],
    }
    output = ROOT / "notebooks" / "rank_forecasting_companion.ipynb"
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
