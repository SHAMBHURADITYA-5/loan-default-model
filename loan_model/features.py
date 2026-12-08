"""Build one row per applicant from the two raw CSV files.

DuckDB does the heavy lifting, so the 400 MB previous-loans file is aggregated
without ever being loaded into memory.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

ID = "SK_ID_CURR"
TARGET = "TARGET"
SENTINEL = 365243  # the source system's code for "no date", not a real day count

# Attributes a US lender may not use, or may use only under tight conditions, when it
# decides on credit (ECOA / Regulation B). They never reach the model. Gender and age
# are kept aside for the audit.
PROTECTED = [
    "CODE_GENDER",
    "NAME_FAMILY_STATUS",
    "DAYS_BIRTH",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
]

# Allowed columns that can stand in for age. The training run drops each group in turn to see
# what it was worth. A missing DAYS_EMPLOYED says the same as no_job_date, so they go together.
AGE_PROXIES = {
    "no_job_date": ["no_job_date", "DAYS_EMPLOYED"],
    "income_type": ["NAME_INCOME_TYPE"],
}

# Columns that add_features makes, so a new-applicant file does not need to have them.
ENGINEERED = [
    "no_job_date",
    "credit_to_income",
    "annuity_to_income",
    "term_months",
    "credit_to_goods",
    "score_mean",
    "score_min",
    "scores_missing",
]

# The previous-loan columns the query reads. Their types are fixed, because a short or empty
# file gives DuckDB nothing to guess them from.
PREVIOUS_TYPES = {
    "NAME_CONTRACT_STATUS": "VARCHAR",
    "DAYS_DECISION": "DOUBLE",
    "AMT_CREDIT": "DOUBLE",
    "AMT_APPLICATION": "DOUBLE",
    "AMT_ANNUITY": "DOUBLE",
    "CNT_PAYMENT": "DOUBLE",
    "NAME_YIELD_GROUP": "VARCHAR",
}

# Only facts known on the day of the new application. Every DAYS_DECISION in this data is
# already in the past, so the filter is a guard: a refreshed file can't leak the future.
PREVIOUS_LOANS_SQL = """
SELECT
    SK_ID_CURR,
    count(*)                                                        AS prev_count,
    avg((NAME_CONTRACT_STATUS = 'Refused')::INT)                    AS prev_refusal_rate,
    sum((NAME_CONTRACT_STATUS = 'Refused' AND DAYS_DECISION >= -365)::INT)
                                                                    AS prev_refused_last_year,
    sum((NAME_CONTRACT_STATUS = 'Approved')::INT)                   AS prev_approved,
    max(DAYS_DECISION)                                              AS prev_last_decision_days,
    min(DAYS_DECISION)                                              AS prev_first_decision_days,
    avg(AMT_CREDIT / nullif(AMT_APPLICATION, 0))                    AS prev_credit_to_asked,
    avg(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN AMT_ANNUITY END)
                                                                    AS prev_avg_annuity,
    avg(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN CNT_PAYMENT END)
                                                                    AS prev_avg_payments,
    avg((NAME_YIELD_GROUP = 'high')::INT)                           AS prev_high_rate_share
FROM previous_loans
WHERE DAYS_DECISION < 0
GROUP BY SK_ID_CURR
"""


def build_table(
    applicants_csv: Path, previous_csv: Path, types: dict[str, str] | None = None
) -> pd.DataFrame:
    """Join applicants to their aggregated loan history and add ratio features.

    `types` fixes the type of applicant columns instead of guessing it from the file.
    """
    with duckdb.connect() as con:
        con.execute("SET memory_limit = '3GB'")
        for name, path, fixed in (
            ("applicants", applicants_csv, types),
            ("previous_loans", previous_csv, PREVIOUS_TYPES),
        ):
            # Without BOOLEAN, Yes/No columns stay text and blanks stay ordinary blanks.
            con.read_csv(
                str(path),
                header=True,
                sample_size=-1,
                auto_type_candidates=["BIGINT", "DOUBLE", "VARCHAR"],
                **({"dtype": fixed} if fixed else {}),
            ).create_view(name)
        df = con.execute(
            f"SELECT a.*, p.* EXCLUDE (SK_ID_CURR) FROM applicants a "
            f"LEFT JOIN ({PREVIOUS_LOANS_SQL}) p USING (SK_ID_CURR) ORDER BY SK_ID_CURR"
        ).df()
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add affordability ratios, score summaries and missing-value flags."""
    out = df.copy()
    out["no_job_date"] = (out["DAYS_EMPLOYED"] == SENTINEL).astype("int8")
    out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].where(out["DAYS_EMPLOYED"] != SENTINEL)

    income = out["AMT_INCOME_TOTAL"].where(out["AMT_INCOME_TOTAL"] > 0)
    out["credit_to_income"] = out["AMT_CREDIT"] / income
    out["annuity_to_income"] = out["AMT_ANNUITY"] / income
    out["term_months"] = out["AMT_CREDIT"] / out["AMT_ANNUITY"].where(out["AMT_ANNUITY"] > 0)
    out["credit_to_goods"] = out["AMT_CREDIT"] / out["AMT_GOODS_PRICE"].where(
        out["AMT_GOODS_PRICE"] > 0
    )

    scores = out[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    out["score_mean"] = scores.mean(axis=1)
    out["score_min"] = scores.min(axis=1)
    out["scores_missing"] = scores.isna().sum(axis=1).astype("int8")
    out["prev_count"] = out["prev_count"].fillna(0)
    return out


def model_columns(df: pd.DataFrame, *, history: bool = True, protected: bool = False) -> list[str]:
    """Return the columns a model may see."""
    banned = {ID, TARGET} | (set() if protected else set(PROTECTED))
    return [
        c for c in df.columns if c not in banned and (history or not c.startswith("prev_"))
    ]


def as_model_input(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select columns and mark text as categorical, so the trees can split on it directly."""
    x = df[columns].copy()
    for col in x.columns:
        if not pd.api.types.is_numeric_dtype(x[col]):
            x[col] = x[col].astype("category")
    return x
