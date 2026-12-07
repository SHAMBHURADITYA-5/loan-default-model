# Loan default model

[![tests](https://github.com/SHAMBHURADITYA-5/loan-default-model/actions/workflows/tests.yml/badge.svg)](https://github.com/SHAMBHURADITYA-5/loan-default-model/actions/workflows/tests.yml)

Predicts which loan applicants will struggle to repay, then asks a harder question: **if you take gender and age out of the model, does it stop treating people differently?**

It doesn't. Dropping gender, age, marital status and family size cost almost no accuracy. But the columns that were left could still guess an applicant's gender with an AUC of 0.89.

![Approval rate by gender and age](reports/approval_by_group.png)

## Results

I trained on 184,506 applicants, made every choice on 61,502 others, and scored the last 61,503 once.

| Model | Test AUC | Gap to the final model (95% interval) |
| --- | ---: | ---: |
| **Final model** (133 features) | **0.769** (0.761 to 0.776) | |
| Logistic regression, same features | 0.760 | 0.009 (0.006 to 0.012) |
| Without past-loan history | 0.762 | 0.007 (0.005 to 0.009) |
| With gender, age and family added back | 0.772 | -0.003 (-0.005 to -0.002) |

Logistic regression comes close. If a lender needed to explain each refusal in plain words, I'd pick it and give up the 0.009.

### The probabilities can be trusted

When the model says 10%, about 10% default. That matters because the approval cutoff depends on it. It's also why I didn't use class weights or oversampling, which push every probability up.

![Predicted against actual default rate](reports/calibration.png)

### The cutoff comes from money

A cutoff of 0.5 makes no sense when only 8% of people default. If a good loan earns 8% of the amount lent and a bad one loses 45%, lending breaks even at a default risk of 15.1%. At that cutoff:

- 86% of applicants are approved
- defaults among them fall from 8.1% to 5.3%
- 44% of all defaulters are turned away

The 8% and 45% are my assumptions. The data doesn't contain them, so here's the result under others:

| Earned on a good loan | Lost on a bad loan | Cutoff | Approved | Gain per 1,000 lent, against approving everyone |
| ---: | ---: | ---: | ---: | ---: |
| 5% | 45% | 10.0% | 75% | 10.4 |
| **8%** | **45%** | **15.1%** | **86%** | **6.4** |
| 12% | 45% | 21.1% | 92% | 3.6 |
| 8% | 30% | 21.1% | 92% | 2.4 |
| 8% | 60% | 11.8% | 80% | 11.7 |

### The fairness check

US lenders face legal limits on using gender, marital status and age, so the model never sees them. I kept gender and age aside to check the outcome.

| Group | Approved | Good customers turned away | Actual default rate |
| --- | ---: | ---: | ---: |
| Women | 88.0% | 9.9% | 7.0% |
| Men | 81.3% | 15.2% | 10.2% |
| Under 30 | 72.3% | 23.7% | 11.5% |
| 62 and over | 96.1% | 3.1% | 4.5% |

The gaps mostly follow real differences in default. They still mean that a young applicant who would have repaid is over seven times as likely to be refused as one aged 62 or more. I wouldn't put this model live without a lender's compliance team deciding what to do about that.

## How I checked for leaks

- Nobody appears in more than one of the three groups.
- Past loans count only if they were decided before the new application.
- Trained on shuffled labels, the model scores 0.479. Anything well above 0.5 would mean the answer was leaking in.

## What it can't tell you

- The data covers one lender and has no dates, so I couldn't test it on a later year. A real lender should.
- It only contains people who were *given* a loan. Nobody knows how the refused ones would have done.
- The top public scores on this data are near 0.80. They use five more tables and large model blends, which I left out.

## Run it

The data is Home Credit's, from [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data). It isn't mine to republish, so download `application_train.csv` and `previous_application.csv` into `data/`.

```bash
pip install -e ".[dev]"
python -m loan_model.train --applicants data/application_train.csv --previous data/previous_application.csv
```

It took about 8 minutes on an 8 GB laptop. DuckDB summarises the 400 MB loan-history file without loading it into memory.

### Score new applicants

Training also saves the model to `reports/model.joblib`, with its column list, its category codes and the approval cutoff. Give it a file of new applicants and their past loans:

```bash
python -m loan_model.predict --applicants data/new_applicants.csv --previous data/previous_application.csv
```

It writes `scores.csv` with each applicant's ID, default risk and whether that risk is under the cutoff. Gender, age and family columns aren't needed. A category that wasn't in training, such as a new job type, is treated as missing and reported, and the other codes stay as they were.

The model file isn't in this repository: you make your own by training. It's a Python pickle, so only load one you trust. And "under the cutoff" is not a lending decision. See the fairness check above.

```bash
pytest
```

The tests use made-up applicants, so they run without the data.

| File | What it does |
| --- | --- |
| [features.py](loan_model/features.py) | Joins the files, builds features, keeps protected columns out |
| [train.py](loan_model/train.py) | Trains, compares and tests |
| [predict.py](loan_model/predict.py) | Saves the model and scores new applicants |
| [evaluate.py](loan_model/evaluate.py) | Intervals, cutoff and fairness check |
| [metrics.json](reports/metrics.json) | Every number on this page |
