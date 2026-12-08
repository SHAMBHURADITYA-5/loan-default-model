"""Train, test once, and write every number and chart used in the README.

    python -m loan_model.train --applicants data/application_train.csv \\
                               --previous data/previous_application.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import evaluate as ev
from .features import AGE_PROXIES, TARGET, as_model_input, build_table, model_columns
from .predict import save_model

SEED = 42
GRID = [
    {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": size, "l2_regularization": l2}
    for lr, leaves, size, l2 in [
        (0.05, 31, 100, 1.0),
        (0.05, 15, 100, 1.0),
        (0.05, 31, 300, 10.0),
        (0.03, 15, 300, 10.0),
        (0.03, 31, 300, 10.0),
        (0.03, 63, 500, 30.0),
    ]
]
# What a lender earns on a good loan and loses on a bad one, as a share of the amount lent.
# These are assumptions, not facts from the data, so the README shows the result for several.
MARGIN, LOSS = 0.08, 0.45
SCENARIOS = [(0.05, 0.45), (0.08, 0.45), (0.12, 0.45), (0.08, 0.30), (0.08, 0.60)]


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """60/20/20 split that keeps the default rate equal in each part."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=SEED)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=SEED)
    return train, valid, test


def boosted(**params) -> HistGradientBoostingClassifier:
    # No class weights: they'd push every probability up and break the approval cutoff.
    return HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        max_iter=params.pop("max_iter", 800),
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=SEED,
        **params,
    )


def logistic():
    number = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    text = make_pipeline(
        FunctionTransformer(lambda x: x.astype(object).where(x.notna(), "missing")),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200),
    )
    return make_pipeline(
        make_column_transformer(
            (number, make_column_selector(dtype_include="number")),
            (text, make_column_selector(dtype_exclude="number")),
        ),
        LogisticRegression(max_iter=1000, C=0.1),
    )


def fit_predict(params: dict, cols: list[str], train: pd.DataFrame, *others: pd.DataFrame):
    """Fit the boosted model and return it with predictions for each other table."""
    full = as_model_input(pd.concat([train, *others]), cols)  # same category codes everywhere
    edges = np.cumsum([len(train), *(len(o) for o in others)])
    model = boosted(**params).fit(full.iloc[: edges[0]], train[TARGET])
    preds = [
        model.predict_proba(full.iloc[a:b])[:, 1] for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    return model, preds


def run(
    df: pd.DataFrame, *, grid: list[dict] = GRID, rounds: int = 500, model_path: Path | None = None
) -> dict:
    """The whole experiment. The test set is scored once, after every choice is made.

    With `model_path`, the final model is also saved for `loan_model.predict`.
    """
    train, valid, test = split(df)
    y_valid, y = valid[TARGET].to_numpy(), test[TARGET].to_numpy()
    cols = model_columns(df)

    tried = []
    for params in grid:
        _, (p_valid,) = fit_predict(params, cols, train, valid)
        tried.append({**params, "valid_auc": float(roc_auc_score(y_valid, p_valid))})
        print("tried", tried[-1], flush=True)
    best = grid[int(np.argmax([t["valid_auc"] for t in tried]))]

    model, (p_valid, p) = fit_predict(best, cols, train, valid, test)
    if model_path:
        x = as_model_input(pd.concat([train, valid, test]), cols)  # the codes fit_predict used
        save_model(model_path, model, x, ev.break_even_cutoff(MARGIN, LOSS))
    variants = {
        "no_loan_history": model_columns(df, history=False),
        "with_protected": model_columns(df, protected=True),
        **{f"without_{k}": [c for c in cols if c not in v] for k, v in AGE_PROXIES.items()},
    }
    p_alt = {name: fit_predict(best, c, train, test)[1][0] for name, c in variants.items()}

    x_train, x_test = train[cols], test[cols]
    p_alt["logistic"] = logistic().fit(x_train, train[TARGET]).predict_proba(x_test)[:, 1]

    # Sanity check: with shuffled labels there is nothing to learn, so a score well above
    # 0.5 would mean the pipeline leaks the answer.
    rng = np.random.default_rng(SEED)
    fake = train.assign(**{TARGET: rng.permutation(train[TARGET].to_numpy())})
    _, (p_fake,) = fit_predict({**best, "max_iter": 100}, cols, fake, test)

    # How well do the allowed columns give away gender? High means removing it isn't enough.
    known = train["CODE_GENDER"].isin(["M", "F"]), test["CODE_GENDER"].isin(["M", "F"])
    sex_train = train[known[0]].assign(
        **{TARGET: (train.loc[known[0], "CODE_GENDER"] == "M").astype(int)}
    )
    _, (p_sex,) = fit_predict({**best, "max_iter": 150}, cols, sex_train, test[known[1]])
    proxy_auc = roc_auc_score(test.loc[known[1], "CODE_GENDER"] == "M", p_sex)

    cutoff = ev.break_even_cutoff(MARGIN, LOSS)
    approve, amount = p < cutoff, test["AMT_CREDIT"].to_numpy()
    n = len(y)
    everyone = np.ones(n, bool)

    def gain(m: float, loss: float, i: np.ndarray) -> float:
        ok = p[i] < ev.break_even_cutoff(m, loss)
        total = ev.profit(y[i], ok, amount[i], m, loss) - ev.profit(
            y[i], everyone, amount[i], m, loss
        )
        return total / amount[i].sum()

    scenarios = []
    for m, loss in SCENARIOS:
        low, high = ev.bootstrap_ci(lambda i, m=m, loss=loss: gain(m, loss, i), n, rounds=rounds)
        c = ev.break_even_cutoff(m, loss)
        scenarios.append(
            {
                "margin": m,
                "loss": loss,
                "cutoff": c,
                "approved": float((p < c).mean()),
                "default_among_approved": float(y[p < c].mean()),
                "gain_share_of_lending": gain(m, loss, np.arange(n)),
                "low": low,
                "high": high,
            }
        )

    gender = test["CODE_GENDER"].to_numpy()
    mf = np.isin(gender, ["M", "F"])
    age = (-test["DAYS_BIRTH"].to_numpy() / 365.25).astype(int)
    band = np.select([age < 30, age < 45, age < 62], ["under 30", "30-44", "45-61"], "62+")

    result = {
        "rows": {"train": len(train), "valid": len(valid), "test": n},
        "features": len(cols),
        "base_rate": float(y.mean()),
        "tried": tried,
        "chosen": best,
        "trees": int(model.n_iter_),
        "valid": ev.scores(y_valid, p_valid),
        "test": ev.scores(y, p),
        "test_auc_ci": ev.bootstrap_ci(lambda i: roc_auc_score(y[i], p[i]), n, rounds=rounds),
        "brier_if_always_base_rate": float(y.mean() * (1 - y.mean())),
        "alternatives": {
            k: {
                **ev.scores(y, v),
                "model_minus_this": ev.auc_gap_ci(y, p, v, rounds=rounds),
            }
            for k, v in p_alt.items()
        },
        "shuffled_label_auc": float(roc_auc_score(y, p_fake)),
        "gender_from_allowed_columns_auc": float(proxy_auc),
        "calibration": ev.calibration_table(y, p),
        "cutoff": {
            "value": cutoff,
            "approved": float(approve.mean()),
            "default_among_approved": float(y[approve].mean()),
            "default_among_rejected": float(y[~approve].mean()),
            "defaults_caught": float((~approve)[y == 1].mean()),
        },
        "scenarios": scenarios,
        "audit_gender": ev.group_audit(y[mf], p[mf], approve[mf], gender[mf]),
        "audit_age": ev.group_audit(y, p, approve, band),
        # The same age audit at the same cutoff, for each model without an age stand-in.
        "audit_age_without": {
            k: ev.group_audit(y, p_alt[f"without_{k}"], p_alt[f"without_{k}"] < cutoff, band)
            for k in AGE_PROXIES
        },
    }
    return result


def charts(result: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange, grey = "#2563a8", "#c8611a", "#8a8f98"

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    cal = pd.DataFrame(result["calibration"]) * [100, 100, 1]
    top = cal[["predicted", "actual"]].max().max() * 1.08
    ax.plot([0, top], [0, top], color=grey, lw=1, ls="--")
    ax.plot(cal["predicted"], cal["actual"], "o-", color=blue)
    ax.text(top * 0.62, top * 0.56, "perfect prediction", color=grey)
    ax.set(xlabel="Predicted default rate (%)", ylabel="Actual default rate (%)")
    ax.set_title("Predicted risk against what happened, test set", loc="left", fontsize=12)
    fig.savefig(out / "calibration.png", dpi=160, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    groups = {**result["audit_gender"]["groups"], **result["audit_age"]["groups"]}
    order = ["F", "M", "under 30", "30-44", "45-61", "62+"]
    names = {"F": "Women", "M": "Men"}
    order = [g for g in order if g in groups]
    vals = [groups[g]["approval_rate"] * 100 for g in order]
    bars = ax.barh(
        [names.get(g, g) for g in order],
        vals,
        color=[orange if g in names else blue for g in order],
    )
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.invert_yaxis()
    ax.set(xlim=(0, 110), xlabel="Approved (%)")
    ax.set_title("Approval rate by gender and age, test set", loc="left", fontsize=12)
    fig.savefig(out / "approval_by_group.png", dpi=160, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--applicants", type=Path, required=True)
    ap.add_argument("--previous", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    table = build_table(args.applicants, args.previous)
    result = run(table, model_path=args.out / "model.joblib")
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2))
    charts(result, args.out)
    print(json.dumps({k: result[k] for k in ("test", "test_auc_ci", "cutoff")}, indent=2))


if __name__ == "__main__":
    main()
