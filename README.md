# Dream Games Case Study: Mobile Game Analytics

> **Passed.** This solution passed the case study round of Dream Games' Data Scientist interview process.

**Company:** Dream Games · **Role:** Data Scientist · **Stage:** Case study (KPIs, A/B test, purchase prediction) · **When:** September 2024

**Notebook:** [`mobile_game_analytics.ipynb`](mobile_game_analytics.ipynb)

## The problem

*Row Match!* is a match 3 mobile game. The case study has three parts, all on event level data served from Google BigQuery:

1. **Health check.** Evaluate the current state of the game through exploratory analysis and cohorted/daily KPIs (ARPU, retention, DAU, ARPDAU, ROAS), and call out positive and negative findings with suggested actions.
2. **A/B test.** Decide which of two variants is better for monetisation and engagement, and support the decision.
3. **Purchase prediction.** Using a user's first 7 days of activity, predict whether they will make a purchase within 30 days of install, including data preparation, feature engineering, model selection and evaluation.

SQL plus a programming language was expected; all aggregation in this solution is done in BigQuery SQL and all modelling in Python.

## The data

Nine BigQuery tables. The data itself stays in the company's project and is not part of this repository; raw user level previews have been removed from the notebook.

| Table | Rows | Content |
|---|---|---|
| `q1_table_install` | 217K | Install events with platform, network, country |
| `q1_table_level_end` | 72.0M | One row per level attempt (win / fail / quit, time, moves) |
| `q1_table_session` | 297.4M | Session events with coin balance, time spent, level |
| `q1_table_revenue` | 65K | Purchases with package type and dollar amount |
| `q1_table_cost` | 1.4K | Daily user acquisition cost by network, platform, country |
| `q2_table_ab_test_enter` / `_revenue` / `_session` | 73K / 75K / 224.1M | A/B test assignment, purchases and sessions |
| `q3_table_user_metrics` | 343K | Day 7 behavioural metrics and Day 30 revenue per user |

To rerun the notebook you need a BigQuery service account key with access to the dataset, saved as `service_account.json` next to the notebook.

## Part 1: Health check of the game

### Where users, revenue and cost come from

![Installs, revenue and cost overview](images/installs_revenue_cost_overview.png)

- One country dominates installs overall, but the leading country differs on Android, so acquisition is not uniform across platforms.
- A single package type (`lovely_packs`) is the main revenue source on both platforms.
- One ad network accounts for the largest share of marketing spend.

### Level difficulty

I binned levels in groups of 100 and defined **win rate = wins / (wins + fails + quits)**.

![Level analysis](images/level_analysis.png)

Win rate falls from above 60% in the first 100 levels to roughly 27% between levels 200 and 700, and average time per attempt climbs steeply over the first 300 levels. That stretch is the difficulty wall where frustration, and with it churn or purchase intent, is most likely.

### KPIs (May 2021, the only complete month)

| KPI | Value | Definition used |
|---|---|---|
| **ARPU** | **$1.10** | Revenue in the month / active users in the month |
| **Day 1 retention** | ~55% | Users with a session exactly 1 day after install |
| **Day 7 retention** | ~39% | Same, 7 days after install |
| **Day 30 retention** | ~29% | Same, 30 days after install |
| **DAU** | grows to ~80K by end of May, then declines | Distinct users with a session per day |
| **ARPDAU** | mostly $0.13 to $0.22 after the first week | Daily revenue / DAU |
| **ROAS** | rises steadily to ~0.4 by end of May | Daily revenue / daily UA cost |
| **CPA** | **$4.44** | UA cost / acquired users |

![KPI dashboard](images/kpi_dashboard.png)

Design choices worth stating:

- **ARPU uses active users, not installs**, because an install that never opens the game is not a user of the product.
- **Retention is "exact day" retention** and ignores users with multiple installs.
- Day 30 retention can only be measured for cohorts installed in the first half of May; later cohorts had not reached day 30 inside the data window, which is why the line drops to zero in the chart.

### Reading the numbers together

- **Positive:** retention is high relative to public mobile game benchmarks, DAU and revenue grew through May, and ROAS improved day after day, so marketing spend is becoming more efficient.
- **Negative:** ARPU ($1.10) is low against a CPA of $4.44. A simple lifetime value estimate, `ARPU / churn − CPA` with churn taken as `1 − D30 retention`, gives 1.10 / (1 − 0.287) − 4.44 ≈ **−$2.90 per user**. Acquisition was not paying back within the observed window.
- **Suggested actions:** increase ARPU, and reduce or reallocate marketing spend so that acquisition cost is in line with the value a user brings.

## Part 2: A/B test

Per user totals were built in SQL (money spent, time spent, maximum level reached) and compared between groups with Welch's t test.

| Metric | Group A | Group B | p value |
|---|---|---|---|
| Total revenue | $439,673 | **$552,916** (+25.8%) | 0.003 |
| Average spend per paying user | $158.04 | **$169.55** | |
| Average time spent per user | **99,965** | 76,357 (−23.6%) | < 0.001 |
| Average maximum level reached | **283** | 154 | < 0.001 |

All three differences are statistically significant. The variants trade off against each other: **Group B monetises better**, with more revenue in total and per payer, while spending roughly a quarter less time in the game and reaching lower levels; **Group A is more engaged** and progresses much further.

**Decision:** B is the better variant for monetisation, A for engagement. If the goal of the test is revenue, ship B, but watch long term retention, because lower engagement today can become lower lifetime value later.

## Part 3: Predicting a purchase within 30 days

**Setup:** 342,519 users, 15 features (country, age, platform, network and 11 day 7 activity metrics), label = `d30_revenue > 0`. Only **7.8%** of users purchase, so this is an imbalanced classification problem and accuracy is not a useful metric.

### Pipeline

1. **Outlier removal:** Isolation Forest (contamination 0.1%) on high variance activity features; 343 users removed.
2. **Stratified train/validation split** (75% / 25%).
3. **Preprocessing:** one hot encoding for platform, network and country; standard scaling for numericals. No imputation needed.
4. **Baseline:** default XGBoost, 93% accuracy but only **19% recall** on purchasers.
5. **Feature selection:** five selectors compared (Extra Trees, Random Forest, mutual information `SelectKBest` with k = 35 and 50, variance threshold). `SelectKBest` with mutual information scored best; I kept k = 35 for a simpler model.
6. **SMOTE** on the training split: recall on purchasers 0.18 → 0.47, balanced accuracy 0.59 → 0.70.
7. **Model selection** on the validation set:

| Model | F1 (purchasers) | Balanced accuracy | Recall (purchasers) | Macro F1 |
|---|---|---|---|---|
| **XGBoost** | **0.409** | 0.702 | 0.475 | **0.675** |
| LightGBM | 0.408 | 0.702 | 0.476 | 0.675 |
| Random Forest | 0.386 | 0.667 | 0.385 | 0.667 |
| AdaBoost | 0.341 | 0.758 | 0.731 | 0.605 |
| Logistic Regression | 0.334 | 0.771 | 0.789 | 0.592 |
| Decision Tree | 0.293 | 0.631 | 0.347 | 0.610 |

8. **Hyperparameter optimisation with Optuna** (TPE sampler, more sample efficient than grid or random search), run twice with different objectives to produce two candidate models.

### Two candidate models

| | Model 1, optimised for recall | Model 2, optimised for macro F1 |
|---|---|---|
| Recall (purchasers) | **0.88** | 0.40 |
| Precision (purchasers) | 0.16 | **0.42** |
| Accuracy | 0.63 | **0.91** |
| Macro F1 | 0.51 | **0.68** |

![Model 1 confusion matrices](images/model1_confusion_matrices.png)

- **Model 1** finds 88% of future purchasers at the cost of many false positives. It suits cheap, broad interventions, for example a targeted offer, where missing a purchaser costs more than contacting a non purchaser.
- **Model 2** is balanced across classes and far more precise, but misses 60% of purchasers and overfits the oversampled training data.

**Recommendation:** Model 1, because the business goal is to find the players who will spend.

### What drives the prediction

![SHAP summary, Model 1](images/model1_shap_summary.png)

**Coin spend** in the first week is the strongest driver: high coin spending goes with a higher probability of purchasing. One country and **booster spend** follow. How a player uses the game economy in week one, and their country, matter far more than acquisition network or platform.

## What I would do next

- Tune the decision threshold against the actual cost of an intervention and the value of a converted purchaser, instead of choosing between two fixed models.
- Constrain the Optuna search: the recall optimised trial converged on a near zero learning rate, which makes the model behave like a coarse rule on a handful of features. A recall objective with a minimum precision constraint would give a more useful model.
- Add regularisation to Model 2 to reduce overfitting.
- For the A/B test, add confidence intervals on the lift, check the sample ratio balance between groups, and use a test that is robust to the heavy tailed revenue distribution (bootstrap or Mann Whitney).
- Build LTV per acquisition cohort and network rather than a single global estimate.

## Tech stack

Google BigQuery (SQL) · Python · pandas · sklearn · XGBoost · LightGBM · imblearn (SMOTE) · Optuna · SHAP · SciPy · seaborn / matplotlib

## More case studies

Each of these also passed the case study round of the interview process it was written for.

- [Ride hailing demand prediction](https://github.com/berkekavak/RideHailingPrediction) (Bolt): spatial clustering, demand forecasting and a driver recommendation
- [US Census income prediction](https://github.com/berkekavak/CensusIncomePrediction) (Dataiku): imbalanced classification with a stakeholder presentation
- [Sales probability of a loan request](https://github.com/berkekavak/LoanSalesProbability) (CHECK24): interpretable vs. black box classification
- [Entity name resolution](https://github.com/berkekavak/EntityNameResolution) (Alpas): fuzzy matching of company names
- [LLM extraction from patient interviews](https://github.com/berkekavak/PatientInterviewExtraction) (mama health): structured data from unstructured text, with evaluation

---

*Independent personal work, published as a portfolio piece. Not affiliated with or endorsed by Dream Games. The company's data and assignment document are not included in this repository.*
