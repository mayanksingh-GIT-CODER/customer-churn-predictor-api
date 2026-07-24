# Model Card: D2C Churn Risk v1.0.0

## Purpose

Prioritise customers for a respectful, human-reviewed retention workflow. The score estimates future inactivity under historical conditions; it does not explain why a customer leaves or prove that outreach will help.

## Model and features

- Calibrated `HistGradientBoostingClassifier`
- Recency, 180-day frequency and spend, tenure, and average order value
- Region excluded from model inputs and retained only for potential auditing
- Stratified customer-level 75/25 development/test split
- Three-fold sigmoid calibration on the development split
- Demonstration threshold selected by held-out F1

## Demonstration dataset

The reproducible generator creates 6,030 orders for 800 pseudonymous customers. It contains no real personal data. The cutoff is 90 days before the latest generated order; features are computed before cutoff and labels in the next 90 days.

Synthetic data validates software integration but does not establish external validity. Production approval requires representative historical data and a time-based backtest.

## Evaluation

Model version: `20260724T174816Z`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8005 |
| PR-AUC | 0.8994 |
| Brier score | 0.1644 |
| Precision | 0.7048 |
| Recall | 0.9213 |
| F1 | 0.7986 |
| Threshold | 0.3911 |

Confusion matrix (`Retained`, `Churned`):

```text
[[24, 49],
 [10, 117]]
```

These figures are specific to the synthetic demonstration cohort and must not be presented as expected production performance.

## Limitations and bias

- Purchase patterns can proxy income, geography, disability, digital access, and other sensitive characteristics.
- Seasonal campaigns, catalog changes, outages, or new customer acquisition can cause drift.
- A risk score is predictive, not causal; a high score does not imply an offer will prevent churn.
- The F1-selected threshold assumes false positives and false negatives have comparable value after class prevalence. Production policy must use real intervention costs and constraints.
- Reason codes compare inputs with cohort medians; they are not causal explanations.

## Ethical safeguards

- Apply contact-frequency limits and honor opt-out preferences.
- Prohibit manipulative offers, vulnerability targeting, exclusion, and personalized price increases.
- Require human review for intervention design.
- Audit error and outreach rates across lawful, consented segments with minimum sample sizes.
- Minimise retention, pseudonymise identifiers, encrypt data, and restrict access.
- Measure campaigns with randomized holdouts.

## Deployment and monitoring

Deploy only behind TLS, authentication, authorization, rate limiting, and structured audit logs. Never log raw transaction histories or direct identifiers.

Monitor:

- feature distribution and missingness drift
- score distribution and calibration
- risk-band and review-queue volume
- segment-level precision, recall, and outreach rates
- realized churn and campaign uplift
- latency, errors, artifact checksum, and model version

Retraining requires lineage, a new immutable version, time-based validation, segment review, security/privacy approval, shadow deployment, and a tested rollback.
