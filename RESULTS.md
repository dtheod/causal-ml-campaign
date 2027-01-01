# Results

Numbers below come from the full synthetic CSV, seed 42. Validation is June and July. Holdout is August and September, scored once after the champion was frozen.

## Baselines

Blanket offers send one arm to every lapsed host. On validation, the best blanket offer is `discount_40`, with IPW 90-day revenue of EUR 1.686 per lapsed host.

## Current champion

The X-learner policy is the champion. On validation it beats blanket `discount_40` by EUR 0.501 per lapsed host (95% interval 0.333 to 0.725). On the holdout months the model policy earns EUR 2.011 per lapsed host, against EUR 1.662 for a blanket 40% discount and EUR 0.920 for no offer.

These figures match the pre-refactor pipeline on the same data, split, and seed.

## Features

Model inputs are the pre-campaign host attributes in `src/features.py`. Treatment, propensity, identifiers, and outcome columns are excluded. Numeric medians and one-hot columns are fit on the training months only.

## Off-policy estimators

`make ope` scores the same validation policies with extra estimators. Champion selection is unchanged: it still uses the Hajek IPW values above. The pipeline Hajek estimator is SNIPW, so those two columns match. `ht_ipw` is the unnormalised Horvitz-Thompson estimator. Outcome models for DM, DR, and Switch-DR are LightGBM reward models fit on the training months. Intervals are 200 bootstrap draws. `obp` 0.5.7 was not installed: it pins Python below 3.11 and older NumPy, pandas, scikit-learn, and torch than this repo uses.

On seed 42 validation (13,841 hosts), X-learner remains the highest-valued policy under Hajek IPW, SNIPW, HT-IPW, DR, and Switch-DR. Direct method ranks T-learner first (EUR 2.744) and is the only estimator that changes the champion. Switch-DR matches DR here because every importance weight is at most 1/0.15 ≈ 6.67, below the Switch-DR threshold of 10.

| Estimator | X-learner | Best blanket | Mean 95% CI width |
| --- | ---: | ---: | ---: |
| Hajek IPW | 2.187 | discount_40 1.686 | 0.325 |
| SNIPW | 2.187 | discount_40 1.686 | 0.325 |
| HT-IPW | 2.220 | discount_40 1.732 | 0.357 |
| DM | 2.602 | bundle_3 1.683 | 0.052 |
| DR | 2.164 | discount_40 1.698 | 0.314 |
| Switch-DR | 2.164 | discount_40 1.698 | 0.314 |

Mean interval width is slightly smaller for DR than for Hajek IPW or HT-IPW. Direct-method intervals are much tighter and should not be read as better coverage.

A stress test redraws 20,000 hosts five times under uniform, globally skewed, and lapse-reason-targeted logging, then compares estimates with Monte Carlo potential-outcome revenue. Across policies and replications, targeted logging raises HT-IPW RMSE to 0.085, against 0.069 for Hajek IPW and DR. For the mismatched blanket `discount_40` policy under targeted logging, Switch-DR bias is -0.010 versus -0.064 for Hajek IPW.

Seed-to-seed validation Hajek IPW for X-learner is 2.187 (seed 42), 2.005 (seed 43), and 2.031 (seed 44). Seeds 43 and 44 rank S-learner first under IPW and DR. Direct method ranks T-learner first on all three seeds.

## Next steps

The default champion rule still uses Hajek IPW. A later change could adopt DR for selection only after checking that the seed-42 ranking is stable under the new estimator.
