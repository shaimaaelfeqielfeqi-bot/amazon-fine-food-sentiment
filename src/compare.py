#!/usr/bin/env python3
"""Print the saved-score comparison table from the three tracked result JSONs.

This script only formats stored metrics. It does not retrain models, recompute
scores, compare predictions pairwise, or rank architectures.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "TF-IDF + Logistic Regression": ROOT / "results" / "results_tfidf.json",
    "DistilBERT": ROOT / "reports" / "distilbert" / "results_distilbert.json",
    "DeBERTa-v3-base": ROOT / "reports" / "debetra" / "results_deberta.json",
}
VIEWS = ("five", "three", "binary")


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Missing comparison input: {path.relative_to(ROOT)}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path.relative_to(ROOT)}: {exc}") from exc


def shared_training_max_length() -> int:
    """Read the shared training.max_length used by the DeBERTa notebook."""
    path = ROOT / "config.yaml"
    if not path.exists():
        raise SystemExit("Missing comparison input: config.yaml")
    in_training = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "training:":
            in_training = True
            continue
        if in_training and line and not line[0].isspace():
            break
        if in_training and line.startswith("  max_length:"):
            match = re.search(r"max_length:\s*(\d+)", line)
            if match:
                return int(match.group(1))
    raise SystemExit("Could not find shared training.max_length in config.yaml")


def stored_max_length(config: Any) -> int:
    if isinstance(config, dict) and "max_length" in config:
        return int(config["max_length"])
    if isinstance(config, str):
        match = re.search(r"\bmax_length=(\d+)\b", config)
        if match:
            return int(match.group(1))
    raise SystemExit("A stored result config is missing max_length")


def format_score(result: dict[str, Any], view: str) -> str:
    try:
        score = result[view]["macro_f1"]
        low, high = result[view]["macro_f1_ci"]
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Stored result is missing {view} macro-F1 or CI") from exc
    return f"{score} ({low}-{high})"


def main() -> None:
    results = {name: load_json(path) for name, path in SOURCES.items()}

    tfidf_cfg = results["TF-IDF + Logistic Regression"]["five"]["config"]
    class_weight = tfidf_cfg.get("class_weight", "not recorded")
    tfidf_recipe = f"max_length=N/A; class_weight={class_weight}"

    distilbert_cfg = results["DistilBERT"]["five"]["config"]
    distilbert_length = stored_max_length(distilbert_cfg)
    weighted = "weighted_ce=True" in str(distilbert_cfg)
    distilbert_loss = "weighted cross-entropy" if weighted else "plain cross-entropy"
    distilbert_recipe = f"max_length={distilbert_length}; {distilbert_loss}"

    deberta_cfg = results["DeBERTa-v3-base"]["five"]["config"]
    deberta_length = stored_max_length(deberta_cfg)
    repo_length = shared_training_max_length()
    if deberta_length != repo_length:
        deberta_recipe = (
            f"stored run max_length={deberta_length}; plain cross-entropy; "
            f"repo notebook/config max_length={repo_length}; Haneen's {repo_length}-token rerun in progress"
        )
    else:
        deberta_recipe = f"stored run max_length={deberta_length}; plain cross-entropy"

    rows = (
        ("TF-IDF + Logistic Regression", tfidf_recipe),
        ("DistilBERT", distilbert_recipe),
        ("DeBERTa-v3-base", deberta_recipe),
    )
    print("| Model | Stored recipe / repo state | Five-class macro F1 (95% CI) | Three-class macro F1 (95% CI) | Binary macro F1 (95% CI) |")
    print("| --- | --- | ---: | ---: | ---: |")
    for name, recipe in rows:
        result = results[name]
        scores = " | ".join(format_score(result, view) for view in VIEWS)
        print(f"| {name} | {recipe} | {scores} |")


if __name__ == "__main__":
    main()
