# Results

Numbers below come from the full synthetic CSV, seed 42. Validation is June and July. Holdout is August and September, scored once after the champion was frozen.

## Baselines

Blanket offers send one arm to every lapsed host. On validation, the best blanket offer is `discount_40`, with IPW 90-day revenue of EUR 1.686 per lapsed host.

## Current champion

The X-learner policy is the champion. On validation it beats blanket `discount_40` by EUR 0.501 per lapsed host (95% interval 0.333 to 0.725). On the holdout months the model policy earns EUR 2.011 per lapsed host, against EUR 1.662 for a blanket 40% discount and EUR 0.920 for no offer.

These figures match the pre-refactor pipeline on the same data, split, and seed.

## Features

Model inputs are the pre-campaign host attributes in `src/features.py`. Treatment, propensity, identifiers, and outcome columns are excluded. Numeric medians and one-hot columns are fit on the training months only.

## Next steps

Compare seed-to-seed variation of the validation policy value before changing learners or features.
