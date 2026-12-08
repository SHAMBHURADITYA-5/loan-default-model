"""Runs on made-up applicants, so no private or licensed data is needed."""

import json

import numpy as np
import pandas as pd
import pytest

from loan_model import evaluate as ev
from loan_model.features import (
    AGE_PROXIES,
    PROTECTED,
    SENTINEL,
    TARGET,
    add_features,
    build_table,
    model_columns,
)
from loan_model.train import charts, run, split


def make_applicants(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 1, n)
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": (rng.uniform(size=n) < 0.4 * (1 - score) ** 2).astype(int),
            "CODE_GENDER": rng.choice(["M", "F"], n),
            "NAME_FAMILY_STATUS": rng.choice(["Married", "Single"], n),
            "DAYS_BIRTH": -rng.integers(21 * 365, 70 * 365, n),
            "CNT_CHILDREN": rng.integers(0, 3, n),
            "CNT_FAM_MEMBERS": rng.integers(1, 5, n),
            "AMT_INCOME_TOTAL": rng.uniform(50_000, 300_000, n),
            "AMT_CREDIT": rng.uniform(50_000, 900_000, n),
            "AMT_ANNUITY": rng.uniform(5_000, 40_000, n),
            "AMT_GOODS_PRICE": rng.uniform(50_000, 900_000, n),
            "DAYS_EMPLOYED": rng.choice([-500, -2000, SENTINEL], n),
            "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner"], n),
            "OCCUPATION_TYPE": rng.choice(["Drivers", "Managers", None], n),
            "EMERGENCYSTATE_MODE": rng.choice(["Yes", "No", None], n),
            "EXT_SOURCE_1": np.where(rng.uniform(size=n) < 0.5, np.nan, score),
            "EXT_SOURCE_2": score,
            "EXT_SOURCE_3": rng.uniform(0, 1, n),
        }
    )


def previous_row(cust: int, status: str, days: int) -> dict:
    return {
        "SK_ID_CURR": cust,
        "NAME_CONTRACT_STATUS": status,
        "DAYS_DECISION": days,
        "AMT_CREDIT": 100.0,
        "AMT_APPLICATION": 0.0 if status == "Canceled" else 80.0,
        "AMT_ANNUITY": 10.0,
        "CNT_PAYMENT": 12.0,
        "NAME_YIELD_GROUP": "high",
    }


@pytest.fixture
def table(tmp_path):
    previous = pd.DataFrame(
        [
            previous_row(1, "Refused", -100),
            previous_row(1, "Refused", -900),
            previous_row(1, "Approved", -50),
            previous_row(1, "Canceled", -10),
            previous_row(1, "Refused", 5),  # after the application: must be ignored
            previous_row(2, "Approved", -30),
        ]
    )
    a, p = tmp_path / "a.csv", tmp_path / "p.csv"
    make_applicants().to_csv(a, index=False)
    previous.to_csv(p, index=False)
    return build_table(a, p)


def test_one_row_per_applicant(table):
    assert len(table) == 3000
    assert table["SK_ID_CURR"].is_unique


def test_loan_history_ignores_anything_after_the_application(table):
    row = table.set_index("SK_ID_CURR").loc[1]
    assert row["prev_count"] == 4
    assert row["prev_refusal_rate"] == pytest.approx(0.5)
    assert row["prev_refused_last_year"] == 1
    assert row["prev_last_decision_days"] == -10
    assert row["prev_credit_to_asked"] == pytest.approx(1.25)  # zero request skipped


def test_yes_no_columns_stay_text(table):
    assert set(table["EMERGENCYSTATE_MODE"].dropna()) == {"Yes", "No"}


def test_applicant_without_history_gets_zero_count(table):
    row = table.set_index("SK_ID_CURR").loc[500]
    assert row["prev_count"] == 0
    assert np.isnan(row["prev_refusal_rate"])


def test_employment_sentinel_becomes_missing_and_flagged():
    out = add_features(make_applicants().assign(prev_count=1.0))
    assert not (out["DAYS_EMPLOYED"] == SENTINEL).any()
    assert (out["no_job_date"] == out["DAYS_EMPLOYED"].isna()).all()


def test_zero_income_gives_missing_ratio_not_infinity():
    df = make_applicants(10).assign(AMT_INCOME_TOTAL=0.0, AMT_ANNUITY=0.0, prev_count=1.0)
    out = add_features(df)
    assert out[["credit_to_income", "term_months"]].isna().all().all()


def test_model_never_sees_protected_columns_id_or_answer(table):
    cols = set(model_columns(table))
    assert cols.isdisjoint({*PROTECTED, "SK_ID_CURR", TARGET})
    assert set(PROTECTED) <= set(model_columns(table, protected=True))
    assert not any(c.startswith("prev_") for c in model_columns(table, history=False))


def test_split_shares_no_applicant_and_keeps_the_default_rate(table):
    parts = split(table)
    ids = [set(p["SK_ID_CURR"]) for p in parts]
    assert sum(map(len, ids)) == len(set.union(*ids)) == len(table)
    rates = [p[TARGET].mean() for p in parts]
    assert max(rates) - min(rates) < 0.005


def test_break_even_cutoff_makes_expected_profit_zero():
    c = ev.break_even_cutoff(0.08, 0.45)
    assert (1 - c) * 0.08 - c * 0.45 == pytest.approx(0)
    with pytest.raises(ValueError):
        ev.break_even_cutoff(0, 0.45)


def test_profit_counts_only_approved_loans():
    y, amount = np.array([0, 1, 1]), np.array([100.0, 100.0, 100.0])
    approve = np.array([True, True, False])
    assert ev.profit(y, approve, amount, 0.1, 0.5) == pytest.approx(10 - 50)


def test_group_audit_approval_ratio():
    y = np.zeros(4)
    approve = np.array([True, False, True, True])
    audit = ev.group_audit(y, y + 0.1, approve, np.array(["a", "a", "b", "b"]))
    assert audit["approval_ratio"] == pytest.approx(0.5)
    assert audit["groups"]["a"]["good_customers_rejected"] == pytest.approx(0.5)


def test_calibration_groups_cover_everyone():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1003)
    cal = ev.calibration_table((rng.uniform(size=1003) < p).astype(int), p)
    assert sum(c["n"] for c in cal) == 1003
    assert all(abs(c["predicted"] - c["actual"]) < 0.15 for c in cal)


def test_whole_run_learns_the_planted_signal_and_nothing_from_noise(table, tmp_path):
    grid = [{"learning_rate": 0.05, "max_leaf_nodes": 8, "min_samples_leaf": 50}]
    result = run(table, grid=grid, rounds=20)
    assert result["test"]["auc"] > 0.65
    assert result["shuffled_label_auc"] < 0.65  # luck can push it below 0.5, only leaks push it up
    assert 0.3 < result["gender_from_allowed_columns_auc"] < 0.7  # gender is random here
    for name in AGE_PROXIES:
        assert f"without_{name}" in result["alternatives"]
        audit = result["audit_age_without"][name]["groups"]
        assert {"under 30", "62+"} <= set(audit)
    json.dumps(result)
    charts(result, tmp_path)
    assert (tmp_path / "calibration.png").exists()


def test_each_age_stand_in_names_columns_the_model_really_sees(table):
    # A misspelt name would drop nothing and report "no effect".
    cols = set(model_columns(table))
    for dropped in AGE_PROXIES.values():
        assert set(dropped) <= cols
