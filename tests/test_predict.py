"""Saving the model and scoring new applicants, all on made-up data."""

import pandas as pd
import pytest
from test_model import make_applicants, previous_row

from loan_model import predict as pr
from loan_model.features import PROTECTED, TARGET, as_model_input, build_table
from loan_model.train import run, split

GRID = [{"learning_rate": 0.05, "max_leaf_nodes": 8, "min_samples_leaf": 50}]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trained")
    a, p, path = folder / "a.csv", folder / "p.csv", folder / "model.joblib"
    raw = make_applicants()
    raw.to_csv(a, index=False)
    history = [previous_row(c, "Approved" if c % 2 else "Refused", -100) for c in range(0, 3000, 3)]
    pd.DataFrame(history).to_csv(p, index=False)
    table = build_table(a, p)
    run(table, grid=GRID, rounds=5, model_path=path)
    return {"raw": raw, "table": table, "previous": p, "path": path}


def score_rows(trained, rows: pd.DataFrame, tmp_path, previous=None) -> pd.DataFrame:
    """Write the rows as a new-applicant file (no answer, nothing protected) and score it."""
    new = tmp_path / "new.csv"
    rows.drop(columns=[TARGET, *PROTECTED], errors="ignore").to_csv(new, index=False)
    return pr.score_files(trained["path"], new, previous or trained["previous"])


def test_saved_model_gives_the_same_risk_as_the_one_that_was_trained(trained, tmp_path):
    bundle = pr.load_model(trained["path"])
    train, valid, test = split(trained["table"])
    full = as_model_input(pd.concat([train, valid, test]), bundle["columns"])
    expected = pd.Series(
        bundle["model"].predict_proba(full.iloc[-len(test) :])[:, 1], index=test["SK_ID_CURR"]
    ).sort_index()
    rows = trained["raw"][trained["raw"]["SK_ID_CURR"].isin(test["SK_ID_CURR"])]
    out = score_rows(trained, rows, tmp_path)
    assert list(out["SK_ID_CURR"]) == list(expected.index)
    assert out["default_risk"].to_numpy() == pytest.approx(expected.to_numpy())
    assert (out["approve"] == (out["default_risk"] < bundle["cutoff"])).all()


def test_an_unseen_category_does_not_shift_the_other_codes(trained, tmp_path):
    bundle = pr.load_model(trained["path"])
    assert bundle["categories"]["OCCUPATION_TYPE"] == ["Drivers", "Managers"]
    rows = trained["table"].head(3).assign(OCCUPATION_TYPE=["Astronauts", "Managers", None])
    x = pr.model_input(bundle, rows)
    # "Astronauts" sorts before "Drivers", so codes rebuilt from this file would move.
    assert list(x["OCCUPATION_TYPE"].cat.codes) == [-1, 1, -1]


def test_one_applicant_with_blank_numbers_and_no_history_can_be_scored(trained, tmp_path):
    row = trained["raw"].head(1).assign(
        EXT_SOURCE_1=None, EXT_SOURCE_3=None, AMT_GOODS_PRICE=None, DAYS_EMPLOYED=None,
        OCCUPATION_TYPE=None,
    )
    empty = tmp_path / "none.csv"
    pd.DataFrame(columns=list(previous_row(0, "Approved", -1))).to_csv(empty, index=False)
    out = score_rows(trained, row, tmp_path, previous=empty)
    assert len(out) == 1
    assert 0 < out["default_risk"].iloc[0] < 1


def test_a_missing_column_is_named(trained, tmp_path):
    with pytest.raises(ValueError, match="EXT_SOURCE_2"):
        score_rows(trained, trained["raw"].head(5).drop(columns="EXT_SOURCE_2"), tmp_path)


def test_predict_command_writes_a_score_for_each_applicant(trained, tmp_path, capsys):
    new, out = tmp_path / "new.csv", tmp_path / "scores.csv"
    trained["raw"].head(4).assign(OCCUPATION_TYPE="Astronauts").to_csv(new, index=False)
    pr.main(
        ["--model", str(trained["path"]), "--applicants", str(new),
         "--previous", str(trained["previous"]), "--out", str(out)]
    )
    assert list(pd.read_csv(out).columns) == ["SK_ID_CURR", "default_risk", "approve"]
    assert len(pd.read_csv(out)) == 4
    assert "Astronauts" in capsys.readouterr().err
