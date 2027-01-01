# ShopSmart: Regression Model Evaluation and Cross-Validation Guide

## Overview

ShopSmart is an e-commerce analytics and machine learning project that predicts product prices using Random Forest Regression.

The project uses a synthetic dataset containing 800 transactions across seven product categories.

Reliable regression evaluation is essential for understanding prediction errors, model generalization, and the limitations of reported performance.

This guide documents regression metrics, cross-validation, baseline comparisons, and recommended evaluation practices.

## 1. Regression Problem

ShopSmart uses supervised machine learning.

Target variable:

`price`

Primary algorithm:

`RandomForestRegressor`

The model attempts to predict numerical product prices from selected transaction and product features.

## 2. Mean Absolute Error

Mean Absolute Error measures the average absolute difference between actual and predicted values.

Formula:

MAE = (1/n) × Σ|Actual - Predicted|

Example:

Actual Prices:
100, 200, 300

Predicted Prices:
110, 190, 320

Absolute Errors:
10, 10, 20

MAE = 40 / 3

MAE ≈ 13.33

### Interpretation

Lower MAE generally indicates better predictive accuracy.

MAE is expressed in the same units as the target variable.

## 3. Root Mean Squared Error

Root Mean Squared Error measures the square root of the average squared prediction error.

Formula:

RMSE = √[(1/n) × Σ(Actual - Predicted)²]

Using the previous example:

Squared Errors:
100, 100, 400

Mean Squared Error:
600 / 3 = 200

RMSE = √200

RMSE ≈ 14.14

### Interpretation

RMSE gives greater weight to large prediction errors.

Lower RMSE generally indicates better predictive performance.

## 4. R² Score

R² measures regression performance relative to a baseline that predicts the mean target value.

Formula:

R² = 1 - (Residual Sum of Squares / Total Sum of Squares)

General interpretation:

- R² = 1: Perfect predictions
- R² = 0: Equivalent to the mean-prediction baseline
- R² < 0: Worse than the mean-prediction baseline

R² should be interpreted alongside MAE and RMSE.

## 5. Reported ShopSmart Performance

The project description reports approximately:

| Metric | Reported Value |
|---|---|
| Test MAE | $11 |
| Test RMSE | $15 |
| Test R² | 0.917 |
| Five-Fold CV RMSE | $18 ± $2 |

These are project-reported results.

They should be verified against saved evaluation artifacts and reproduced using the documented training configuration.

The reported performance should also be reassessed after checking for target leakage.

## 6. Train/Test Split

A train/test split separates model development data from final evaluation data.

Recommended process:

1. Define the prediction target.
2. Identify available input features.
3. Split the dataset.
4. Fit preprocessing on training data.
5. Train the model.
6. Evaluate using held-out test data.

The test set should not influence feature engineering or model selection.

## 7. Stratification by Price Tier

The project description uses price bins for stratified splitting.

This can help maintain representation across different price ranges.

However, price bins derived from the target should not automatically be included as prediction features.

Stratification and model feature selection serve different purposes.

## 8. Five-Fold Cross-Validation

Five-fold cross-validation divides the development dataset into five subsets.

For each iteration:

1. Use four folds for training.
2. Use one fold for validation.
3. Train the model.
4. Evaluate the validation predictions.
5. Repeat until every fold has been used for validation.

The resulting scores provide information about performance variability.

Cross-validation should be performed on development data rather than repeatedly using the final test set.

## 9. Cross-Validation Leakage Prevention

All learned preprocessing operations should be fitted within the training portion of each fold.

Examples include:

- Missing value imputation
- Feature scaling
- Category encoding
- Target-dependent feature engineering

Target-derived category statistics require additional safeguards.

A scikit-learn Pipeline can help organize leakage-safe preprocessing.

## 10. Baseline Model Comparison

A regression model should be compared against simple baselines.

Recommended baselines include:

- Mean price prediction
- Median price prediction
- Category-level baseline
- DummyRegressor

A more complex model should demonstrate meaningful improvements over an appropriate baseline.

## 11. Residual Analysis

A residual is the difference between an actual value and its prediction.

Residual = Actual Price - Predicted Price

Residual analysis can help identify:

- Systematic prediction bias
- Large prediction errors
- Category-specific weaknesses
- Price-range-specific errors
- Potential outliers

Recommended visualizations include:

- Residual distribution
- Residuals versus predicted values
- Actual versus predicted values
- Error by product category

## 12. Overfitting

Overfitting occurs when a model learns training-specific patterns that do not generalize well.

Potential indicators include:

- Very low training error
- Significantly higher validation error
- Unstable cross-validation scores

Recommended approaches include:

- Cross-validation
- Hyperparameter tuning
- Feature selection
- Leakage prevention
- Additional representative data

## 13. Underfitting

Underfitting occurs when a model fails to capture important relationships in the data.

Potential indicators include:

- High training error
- High validation error
- Weak performance against simple baselines

Possible improvements include better features or a more suitable model.

## 14. Category-Level Evaluation

Overall metrics may hide poor performance in individual product categories.

Recommended analysis includes:

- MAE by category
- RMSE by category
- Sample count by category
- Residual distribution by category

Category-level results should be interpreted carefully when sample sizes are small.

## 15. Reproducibility

Recommended practices include:

- Fixed random states
- Dataset version tracking
- Dependency version tracking
- Saved model parameters
- Documented feature definitions
- Saved evaluation metrics
- Consistent preprocessing
- Preserved experiment outputs

## 16. Recommended Validation Tests

Suggested tests include:

- MAE calculation correctness
- RMSE calculation correctness
- R² calculation correctness
- Missing prediction handling
- Prediction length validation
- Baseline model comparison
- Cross-validation reproducibility
- Target leakage detection
- Feature availability during inference
- Model serialization consistency

These are recommended scenarios, not evidence that additional tests have been executed.

## 17. Future Improvements

Potential enhancements include:

- Automated regression evaluation
- Hyperparameter optimization
- Learning curves
- Prediction interval estimation
- Feature importance analysis
- SHAP explanations
- Model monitoring
- Automated evaluation reports

These are future improvements, not claims of existing functionality.

## Conclusion

Reliable regression evaluation requires more than reporting MAE, RMSE, and R².

ShopSmart should combine baseline comparisons, cross-validation, residual analysis, leakage prevention, and reproducibility checks.

These practices provide a stronger foundation for trustworthy product price prediction.
