"""Save a trained model and score new applicants with it.

    python -m loan_model.predict --model reports/model.joblib --applicants new.csv \\
                                 --previous their_previous_loans.csv --out scores.csv

The model file is a Python pickle: only load one that you or someone you trust made.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from .features import ENGINEERED, ID, build_table


def save_model(path: Path, model, x: pd.DataFrame, cutoff: float) -> None:
    """Store the model with the columns, in order, and the category list behind each code.

    `x` is the model input the codes came from.
    """
    categories = {
        c: list(x[c].cat.categories) for c in x.columns if isinstance(x[c].dtype, pd.CategoricalDtype)
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "columns": list(x.columns), "categories": categories, "cutoff": cutoff}, path
    )


def load_model(path: Path) -> dict:
    return joblib.load(path)


def model_input(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Encode new rows exactly as in training.

    A category the model never saw counts as missing. It gets no code of its own, so it
    can't move the codes of the others.
    """
    out = {}
    for col in bundle["columns"]:
        known = bundle["categories"].get(col)
        if known is None:
            out[col] = pd.to_numeric(df[col]).astype("float64")
        else:
            values = df[col].where(df[col].isin(known))
            out[col] = pd.Series(pd.Categorical(values, categories=known), index=df.index)
    return pd.DataFrame(out, index=df.index)


def score_files(model_path: Path, applicants_csv: Path, previous_csv: Path) -> pd.DataFrame:
    """One row per applicant: default risk, and whether it is under the approval cutoff."""
    bundle = load_model(model_path)
    columns, categories = bundle["columns"], bundle["categories"]
    given = [c for c in columns if c not in ENGINEERED and not c.startswith("prev_")]

    header = set(pd.read_csv(applicants_csv, nrows=0).columns)
    missing = [c for c in [ID, *given] if c not in header]
    if missing:
        raise ValueError(f"{applicants_csv} lacks these columns: {', '.join(missing)}")

    # A short file can't be trusted to show its own types: a blank number looks like text.
    types = {c: "VARCHAR" if c in categories else "DOUBLE" for c in given}
    df = build_table(applicants_csv, previous_csv, types=types)

    for col, known in categories.items():
        unseen = sorted(set(df[col].dropna()) - set(known))
        if unseen:
            print(f"note: {col} has values not seen in training, treated as missing: {unseen}",
                  file=sys.stderr)

    risk = bundle["model"].predict_proba(model_input(bundle, df))[:, 1]
    return pd.DataFrame(
        {ID: df[ID].astype("int64"), "default_risk": risk, "approve": risk < bundle["cutoff"]}
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("reports/model.joblib"))
    ap.add_argument("--applicants", type=Path, required=True)
    ap.add_argument("--previous", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("scores.csv"))
    args = ap.parse_args(argv)

    scores = score_files(args.model, args.applicants, args.previous)
    scores.to_csv(args.out, index=False)
    approved = int(scores["approve"].sum())
    print(f"{len(scores)} applicants scored, {approved} under the cutoff: {args.out}")


if __name__ == "__main__":
    main()
