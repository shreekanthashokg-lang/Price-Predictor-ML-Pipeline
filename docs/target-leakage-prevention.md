# ShopSmart: Target Leakage Prevention and Feature Engineering Guide

## Overview

ShopSmart is an e-commerce analytics and machine learning project that predicts product prices using Random Forest Regression.

The project uses transaction-level features, product categories, customer ratings, and engineered statistical features.

Reliable price prediction requires ensuring that training and inference features do not reveal the target variable.

This document identifies potential target leakage risks and recommends validation practices.

## 1. What Is Target Leakage?

Target leakage occurs when information unavailable at prediction time is used during model training.

This can produce overly optimistic evaluation metrics.

A model may appear accurate during testing but perform poorly when predicting genuinely unknown prices.

## 2. Prediction Target

The ShopSmart regression target is:

`price`

The objective is to estimate a product's price using information available before the prediction is made.

## 3. Current Documented Features

The project description lists:

- units_sold
- customer_rating
- cat_avg_price
- cat_avg_rating
- cat_total_units
- cat_sales_share
- category
- price_bin

Each feature should be evaluated for target leakage and prediction-time availability.

## 4. Price Bin Leakage

The `price_bin` feature represents a category derived from product price.

If price bins are calculated using the actual target price, the model receives information about the value it is supposed to predict.

This creates target leakage.

### Recommendation

Do not use target-derived price bins as model inputs when predicting an unknown price.

Price bins may still be useful for:

- Exploratory data analysis
- Price distribution reporting
- Stratified train/test splitting

Price bins should not be included as prediction features unless their values are independently available before prediction.

## 5. Category Average Price

The `cat_avg_price` feature represents average price within a product category.

This feature requires careful handling.

### Potential Problem

If category averages are calculated using the entire dataset before splitting, test-set prices may influence training features.

### Recommendation

Calculate category averages using training data only.

During inference, apply previously learned category statistics.

Do not calculate category averages using unknown target prices.

Out-of-fold or appropriately cross-fitted target encoding may be required during model training.

## 6. Category Sales Share

The `cat_sales_share` feature represents the category's contribution to total sales.

The dataset defines:

`sales = price × units_sold`

Therefore, sales-derived features may contain information about the target price.

### Recommendation

Verify whether sales information is genuinely available before prediction.

Avoid using target-derived sales aggregates calculated from held-out observations.

## 7. Prediction-Time Feature Availability

Every input feature should satisfy this requirement:

The feature must be available at the time the price prediction is requested.

Potential concerns include:

- Actual transaction sales
- Target-derived price tiers
- Future purchase activity
- Category statistics calculated using held-out data

Feature availability should be documented explicitly.

## 8. Train/Test Split

A recommended evaluation workflow is:

1. Load the dataset.
2. Validate input records.
3. Define the prediction target.
4. Identify leakage-prone features.
5. Split training and testing data.
6. Fit preprocessing using training data.
7. Generate leakage-safe features.
8. Train the regression model.
9. Evaluate on held-out data.

Test targets must not influence feature generation.

## 9. Cross-Validation

Cross-validation should reproduce the complete training workflow within each fold.

For every fold:

1. Identify training and validation records.
2. Fit preprocessing on the training fold.
3. Calculate training-only reference statistics.
4. Transform validation records without using validation targets.
5. Train the model.
6. Evaluate predictions.

Any target-dependent encodings require special handling to avoid training-row self-leakage.

## 10. Model Evaluation

The project description reports approximately:

- MAE: $11
- RMSE: $15
- R²: 0.917
- Five-fold CV RMSE: $18 ± $2

These are project-reported results.

They should be re-evaluated after confirming that feature engineering is leakage-free.

This document does not establish that the reported metrics are invalid.

## 11. Recommended Validation Tests

Suggested tests include:

- Target column excluded from input features
- Price-derived bins excluded from prediction features
- Category statistics fitted on training data only
- Validation targets excluded from feature generation
- Unknown categories handled safely
- Inference works without actual price
- Cross-validation prevents target leakage
- Repeated training produces reproducible results

These are recommended scenarios, not evidence that tests have been executed.

## 12. Future Improvements

Potential enhancements include:

- Leakage-safe feature engineering transformers
- Cross-fitted category target encoding
- Automated feature availability checks
- Regression testing
- Model performance comparison
- Prediction-time feature validation
- Feature lineage documentation

## Conclusion

Preventing target leakage is essential for trustworthy machine learning evaluation.

ShopSmart should ensure that all prediction features are available before the target price is known.

Careful handling of price bins, category statistics, and sales-derived features will support more reliable model evaluation and future inference.
