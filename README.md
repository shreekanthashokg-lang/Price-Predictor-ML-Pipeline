# 🛒 ShopSmart — E-COMMERCE ANALYTICS & PRICE PREDICTON 

### MINI PROJECT: SHOPSMART PRICE-PREDICTOR ML PIPELINE

**END-TO-END DATA ANALYTICS AND MACHINE LEARNING PROJECT**

**AUTHOR:** SHREEKANTH A GUTTEDAR
**Domain:** E-COMMERCE ANALYTICS | MACHINE LEARNING | PREDICTIVE ANALYSIS
**Project Type:** ACADEMIC / PORTFOLIO  MINI PROJECT
**Dataset:** Synthetic E-Commerce TRANSACTION DATASET
**Records:** 800 TRANSACTIONS
**Product CATAGORIES:** 7
**ML Task:** PRICE PREDICTION  / REGRESSION
**PRIMARY ALGORITHM:** RANDOM FOREST REGRESSOR

---

## 📌 PROJECT OVERVIEW

**ShopSmart** is AND END-TO-END E-COMMERCE ANALYTICS AND MACHINE Learning PROJECT DESIGNED TO ANALYZE TRANSACTION-LEVEL shopping data and build a MACHINE LEARNING MODEL capable of predicting product prices.

THE PROJECT COMBINED :

* DATA LOADING AND VALIDATION
* DATA CLEANING
* EXPLORATORY DATA ANALYSIS (EDA)
* FEATURE ENGINEERING
* Statistical ANALYSIS
* SALES ANALYTICS
* Customer rating analysis
* Category-level ANALYSIS
* Machine learning MODEL development
* CROSS-VALIDATION
* Model EVALUATION
* MODEL SERILIZATIONS
* Automated REPORTING
* DATA VISUALIZATION

THE PROJECT USES A **SYNTHETIC DATASET CONTAINING 800 E-COMMERCE TRANSACTIONS ACROSS PRODUCT CATEGORIES**.

THE MACHINE LEARNING component treats **`price` as the target variable** and uses transaction, product, category, RATTING, sales, and engineered statistical features to predict the expected product price.

THE ENTIRE WORKFLOW IS IMPLEMENTED AS A Reusable Python pipeline so that the same feature engineering and preprocessing logic can be applied during both **model training and inference**.

---

# 🎯 PROJECT OBJECTIVES

THE MAIN OBJECTIVE 
ShopSmart IS TO DEMONSTRATE HOW RAW  E-COMMERCE TRANSACTION DATA CAN BE TRANSFORMED INTO ACTIONABLE BUSINESS INSIGHTS AND AN OPERATIONAL MACHINE LEARNING MODEL. 

### PRIMARY OBJECTIVES 

1. LOAD AND VALIDATE E-COMMERCE TRANSACTION DATA.
2. Identify missing values and data-quality ISSUES.
3. Clean and preprocess the dataset.
4. Analyze product and category-level sales PERFORMANCE.
5. Analyze pricing patterns across categories.
6. Analyze CUSTOMER RATINGS.
7. Create meaningful derived features.
8. Build a machine learning regression PIPELINE.
9. Predict product prices using Random Forest Regression.
10. Evaluate model performance using multiple metrics.
11. Perform 5-fold cross-validation.
12. Save the trained model for future inference.
13. Generate automated analytical REPORTS.
14. PRODUCE VISUALIZATION Charts FOR ANALYSIS.
15. Maintain a Clean and MModular Project ARCHITECTURE.

---

# 💼 BASIC BUSINESS PROBLEM

E-COMMERCE PLATFORMS GENERATE LARGE AM0UNTS OF TRANSACTION DATA
CONTAINING INFORMATION ABOUT :

* PRODUCTS
* CATEGORIES 
* PRICES
* UNITS SOLD
* CUSTOMER RATTINGS
* SALES
* TRANSACTION DATES

UNDERSTANDING  PRICING PATTERNS CAN HELP BUSINESSES WITH :

* PRICING STRATERGIES
* Product positioning
* Category analysis
* Revenue optimization
* Inventory planning
* Product comparison
* MARKET ANALYSIS
* Demand-related DECISION MAKING

SHOPSMART DEMONSTRATES HOW MACHINE LEARNING CAN LEARN RELATIONSHIPS BETWEEN TRANSACTION.  characteristics and product prices.

FOR EXAMPLE:

> GIVEN THE CATEGORY, Units Sold, Customer Rating, Sales-Related Information, Category Statistics, AND Price tier, can a machine learning model estimate the expected product price?

THIS PROJECT ANSWERS THAT QUESTION USING A SUPERVISED REGRESSION APPROACH.

---

# 🔄 WORKFLOW

```text
                 ┌──────────────────────┐
                 │   Raw E-Commerce     │
                 │       Dataset        │
                 │     800 Records       │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ Data Loading &       │
                 │ Validation           │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ Data Cleaning        │
                 │ & Quality Checks     │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ Exploratory Data     │
                 │ Analysis             │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ Feature Engineering  │
                 │ Date / Category /    │
                 │ Price Features       │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ Train/Test Split     │
                 │ Stratified by Price  │
                 │ Tier                 │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ ML Preprocessing     │
                 │ Scaling + Encoding   │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ Random Forest        │
                 │ Regressor            │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ Cross Validation     │
                 │ & Evaluation         │
                 └──────────┬───────────┘
                            │
                 ┌──────────┴───────────┐
                 ▼                      ▼
        ┌────────────────┐      ┌────────────────┐
        │ Saved ML Model │      │ Analytics      │
        │   model.pkl   │      │ Reports + PNGs │
        └────────────────┘      └────────────────┘
```

---

# 📁 PROJECT STRUCTURE

```text
ShopSmart/
│
├── data/
│   └── shop_data.csv
│       └── 800 synthetic e-commerce transactions
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   │   └── Data loading, validation and cleaning
│   │
│   ├── features.py
│   │   └── Feature engineering and category statistics
│   │
│   ├── visualize.py
│   │   └── Visualization functions and dashboard generation
│   │
│   └── utils.py
│       └── Logging, model persistence, timers and JSON utilities
│
├── models/
│   ├── __init__.py
│   ├── train_model.py
│   │   └── Model training, cross-validation and evaluation
│   │
│   ├── model.pkl
│   │   └── Serialized trained ML pipeline
│   │
│   └── metrics.json
│       └── Model performance metrics
│
├── reports/
│   ├── sales_analysis.md
│   │   └── Static analytical report
│   │
│   ├── generate_report.py
│   │   └── Automated report generation
│   │
│   ├── sales_report.txt
│   │   └── Generated analytical report
│   │
│   └── figures/
│       ├── chart_01.png
│       ├── chart_02.png
│       ├── chart_03.png
│       ├── chart_04.png
│       ├── chart_05.png
│       ├── chart_06.png
│       ├── chart_07.png
│       └── chart_08.png
│
├── notebooks/
│   └── Jupyter notebooks for experimentation and EDA
│
├── requirements.txt
│
└── README.md
```

---

# 📊 DATASET DESCRIPTION

THE PROJECT USES A SYNTHETIC E-COMMERCE  TRANSACTION DATASET CONTAINING **800 TRANSACTION RECORDS**.

EACH RECORD REPRESENTS A PRODUCT TRANSACTION/SESSION.

## DATASET COLUMNS 

| COLUMN            | DATA TYPE| DESCRIPTION                     |
| ----------------- | --------- | ------------------------------- |
| `date`            | datetime  | Transaction date                |
| `product_id`      | string    | Unique product identifier       |
| `product_name`    | string    | Product display name            |
| `category`        | string    | Product category                |
| `price`           | float     | Product unit price              |
| `units_sold`      | integer   | Number of units sold            |
| `customer_rating` | float     | Customer rating from 1.0 to 5.0 |
| `sales`           | float     | Total transaction sales         |

### SALES CALCULATION

```text
sales = price × units_sold
```

EXAMPLE :

```text
Price = $150
Units Sold = 3

Sales = $150 × 3
      = $450
```

---

# 🏷️ PRODUCT CATEGORIES

THE DATASET CONTAINS PRODUCTS distributed across **7 E-COMMERCE categories**.

THE CATEGORY INFORMATION category information is important because products belonging to different categories can have significantly different pricing patterns.

CATEGORY-LEVEL INFOROMATION IS THEREFORE INCORPORATED INTO THE FEATURE ENGINEERING PROCESS. 

---

# 🧹 DATA PREPROCESSING

BEFORE MODEL TRAINING, THE DATASET GOES THROUGH A VALIDATIO AND CLEANING STAGE.

### DATA VALIDATION INCLUDES :

* Checking dataset dimensions
* Checking column names
* Checking data types
* Checking missing values
* Checking duplicate records
* Checking invalid numerical values
* Checking category consistency
* CHECKING RATE CHANGES
* Checking date formatting
* Verifying sales calculations

### MISSING VALUES

`customer_rating` CONTAINS APPROXIMATELY **3% nullable values**.

THESE VALUES ARE HANDLED DURING PREPROCESSING SO THAT THE MACHINE LEARNING PIPELINE CAN SAFELY PROCESS THE DATASET.
---

# 🔎 EXPLORATORY DATA ANALYSIS

EDA IS PERFORMED TO UNDERSTAND THE  underlying characteristics of the E-COMMERCE DATASET.

THE ANALYSIS FOCUSES ON :

### PRODUCT ANALYSIS 

* NUMBER OF UNIQUE OF Products
* Product-level sales
* Product prices
* Units sold per product

### CATEGORY ANALYSIS 

* CATEGORY SALES
* Average category price
* Total units sold by category
* Average customer rating
* Category contribution to overall sales

### CUSTOMER RATING ANALYSIS 

* Rating distribution
* Average rating
* Missing ratings
* Relationship between ratings and sales

### PRICE ANALYSIS

* Price distribution
* Price tiers
* Category-level price differences
* Relationship between price and units sold

### TIME ANALYSIS

* TRANSACTION DATE DISTRIBUTION 
* Daily transaction patterns
* Date-based feature generation

---

# 📈 DATA VISUALIZATION

THIS PROJECT CONTAINS **8 visualization functions** DESIGNED TO COMMUNICATE IMPORTANT BUSINESS INSIGHTS. 

POSSIBLE ANALYTICAL VISUALIZATIONS INCLUDES :

1. SALES BY CATEGORY
2. Average Price by Category
3. Units Sold by Category
4. Customer Rating Distribution
5. PRICE DISTRIBUTION
6. Sales Distribution
7. Price vs Units Sold
8. Category Performance Dashboard

THE VUSUALIZATIONS ARE AUTOMATICALLY GENERATED INTO :

```text
reports/figures/
```

This makes the project suitable for both GitHub presentation and portfolio demonstration.

---

# ⚙️ FEATURE ENGINEERING

Feature engineering is one of the most important components of the project.

Raw transaction data is transformed into additional predictive variables.

The feature engineering process is implemented in:

```text
src/features.py
```

---

## 📅 DATE FEATURES

THE TRANSACTION DATE CAN BE  transformed into useful temporal features such as:

```text
year
month
day
day_of_week
week_of_year
```

THESE FEATURES ALLOW THE MODEL TO  capture potential time-related patterns.

---

# 💰 PRICE BINNING

Price values are divided into meaningful price tiers.

FOR EXAMPLE:

```text
Low Price
Medium Price
High Price
Premium Price
```

The resulting `price_bin` feature represents the relative pricing tier of a transaction.

THIS FEATURE CAN HELP CAPTURE NONLINEAR PRICING RELATIONSHIPS. 

---

# 🏷️ CATEGORY STATISTICS

Category-level aggregate statistics are calculated to provide additional contextual information.

The engineered features include:

```text
cat_avg_price
cat_avg_rating
cat_total_units
cat_sales_share
```

### `cat_avg_price`

Average product price within the category.

### `cat_avg_rating`

Average customer rating within the category.

### `cat_total_units`

Total number of units sold within the category.

### `cat_sales_share`

The category's contribution to total sales.

These features provide the model with broader category-level context instead of relying only on individual transaction values.

---

# 🤖 MACHINE LEARNING PROBLEM

## PROBLEM TYPE 

**Supervised Learning — Regression**

### TARGET VARIABLE 

```text
price
```

The model attempts to predict the numerical price of a product.

### INPUT FEATURES 

```text
units_sold
customer_rating
cat_avg_price
cat_avg_rating
cat_total_units
cat_sales_share
category
price_bin
```

---

# 🌲 MACHINE LEARNING ALGORITHM

THIS COMPLETE PROJECT USES :

## RANDOM FOREST REGRESSOR

```text
RandomForestRegressor
```

with:

```text
n_estimators = 200
```

RANDOM FOREST IS SELECTED BECAUSE IT CAN EFFECTIVELY MODEL:

* Nonlinear relationships
* Feature interactions
* Mixed numerical and categorical information
* Complex relationships between sales and pricing variables

It also provides a robust baseline for tabular regression problems.

---

# 🔄 MACHINE LEARNING PIPELINE

THE PROJECT USES A SCIKIT-LEARN PIPELINE.

CONCEPTUALLY:

```text
Raw Features
     │
     ▼
Feature Selection
     │
     ▼
Numerical Preprocessing
     │
     ├── Missing Value Handling
     │
     └── StandardScaler
     │
     ▼
Categorical Preprocessing
     │
     └── OneHotEncoder
     │
     ▼
Random Forest Regressor
     │
     ▼
Predicted Price
```

The pipeline ensures that preprocessing and model training are connected into a single reusable object.

---

# 🛡️ DATA LEAKAGE PREVENTION

One of the important design decisions is preventing information from the test set from leaking into model training.

The preprocessing components are fitted only on the training data.

This includes:

* StandardScaler
* OneHotEncoder
* Missing-value handling
* Model training

The pipeline also ensures that preprocessing is performed correctly during cross-validation.

This produces a more reliable estimate of model performance.

---

# 📊 TRAIN / TEST SPLIT

THE DATASET IS DIVIDED INTO TRAINING AND TESTING SETS.

A stratified split is used based on:

```text
price_bin
```

This ensures that different price tiers are reasonably represented in both training and testing datasets.

Conceptually:

```text
800 Transactions
       │
       ├───────────────┐
       │               │
       ▼               ▼
 Training Set       Test Set
       │               │
       ▼               ▼
 Model Training    Final Evaluation
```

---

# 🔁 CROSS-VALIDATION

The project uses **5-fold cross-validation**.

The training data is divided into five subsets.

```text
Fold 1 → Validation
Fold 2 → Validation
Fold 3 → Validation
Fold 4 → Validation
Fold 5 → Validation
```

Each fold is used as the validation set once while the remaining folds are used for training.

This provides a more stable estimate of model performance than relying only on a single train/test split.

---

# 📏 MODEL EVALUATION

The model is evaluated using three primary regression metrics.

## 1. MEAN ABSOLUTR ERROR — MAE

MAE measures the average absolute difference between actual and predicted prices.

```text
MAE = Average(|Actual - Predicted|)
```

Current expected performance:

```text
Test MAE ≈ $11
```

A lower MAE indicates better prediction accuracy.

---

## 2.ROOT MEAN SQUARD ERROR  — RMSE

RMSE gives higher importance to larger prediction errors.

```text
RMSE = √Mean((Actual - Predicted)²)
```

CURRENT EXPECTED PERFORMANCE : 

```text
Test RMSE ≈ $15
```

Lower RMSE indicates fewer large prediction errors.

---

## 3. R² SCORE

R² MEASURES HOW MUCH OF THE VARIATION IN THE TARGET VARIABLE IS EXPLAINED BY THE MODEL. 

Current expected result:

```text
R² = 0.917
```

This means the model explains approximately **91.7% of the variance in the target price** on the test data.

---

# 🏆 MODEL PERFORMANCE

| Metric          |                Result |
| --------------- | --------------------: |
| Target          |               `price` |
| Problem         |            Regression |
| Algorithm       | RandomForestRegressor |
| Number of Trees |                   200 |
| Test MAE        |                 ≈ $11 |
| Test RMSE       |                 ≈ $15 |
| Test R²         |             **0.917** |
| 5-Fold CV RMSE  |            ≈ $18 ± $2 |

> Note: Exact metrics may vary slightly depending on the generated dataset, random state, library versions, and training configuration.

---

# 💾 MODEL SERIALIZATION

After training, the complete machine learning pipeline is saved using `joblib`.

```text
models/model.pkl
```

The saved object contains the trained preprocessing and prediction pipeline.

This allows the model to be loaded later without retraining.

Example:

```python
import joblib

pipeline = joblib.load("models/model.pkl")
```

---

# 🔮 MODEL INFERENCE

A new transaction can be passed through the same feature engineering workflow.

EXAMPLE INPUTS :

```python
new_row = pd.DataFrame([{
    "date": pd.Timestamp("2024-02-01"),
    "product_name": "Smart Watch",
    "category": "Electronics",
    "units_sold": 3,
    "customer_rating": 4.2,
    "sales": 450.0,
}])
```

The same feature engineering functions are then applied:

```python
new_row = add_date_features(new_row)
new_row = add_price_bins(new_row)
new_row = add_category_stats(new_row)
```

THE FINAL FEATURES are selected:

```python
FEATURES = [
    "units_sold",
    "customer_rating",
    "cat_avg_price",
    "cat_avg_rating",
    "cat_total_units",
    "cat_sales_share",
    "category",
    "price_bin"
]
```

THE PREDICTION is generated using:

```python
predicted_price = pipeline.predict(new_row[FEATURES])
```

Finally:

```python
print(f"Predicted price: ${predicted_price[0]:.2f}")
```

---

# ⚠️ IMPORTANT INFERENCE CONSIDERATION

Category-level features such as:

```text
cat_avg_price
cat_avg_rating
cat_total_units
cat_sales_share
```

depend on category-level historical information.

Therefore, in a production environment, these statistics should be calculated from a controlled reference/training dataset or feature store rather than recalculated inconsistently for every new transaction.

This maintains consistency between training and inference.

---

# 📄 AUTOMATED REPORT GENERATION

The project contains:

```text
reports/generate_report.py
```

This script generates analytical reports automatically.

### TEXT ONLY REPORT

```bash
python reports/generate_report.py
```

### REPORT + Visualizations

```bash
python reports/generate_report.py --charts
```

Generated outputs include:

```text
reports/sales_report.txt
reports/figures/*.png
```

This makes the project reproducible and reduces manual reporting work.

---

# 🧩 MODULAR CODE ARCHITECTURE

The project is divided into independent Python modules.

### `data_loader.py`

Responsible for:

* Reading CSV files
* Validating columns
* Cleaning data
* Checking data quality

### `features.py`

Responsible for:

* Date features
* Price bins
* Category statistics
* Feature transformation

### `visualize.py`

Responsible for:

* Charts
* EDA visualizations
* Dashboard generation

### `utils.py`

Responsible for:

* Logging
* Timing utilities
* JSON operations
* Saving models
* Loading models

### `train_model.py`

Responsible for:

* Loading data
* Feature preparation
* Train/test split
* Pipeline creation
* Model training
* Cross-validation
* Evaluation
* Model serialization

### `generate_report.py`

Responsible for:

* Loading analytical results
* Generating text reports
* Creating visualization outputs

---

# 🚀 QUICK START

## 1. Clone the project

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd ShopSmart
```

## 2. Create a virtual environment

### WINDOWS

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. INSTALL DEPENDIES

```bash
pip install -r requirements.txt
```

## 4.TRAIN THE MODEL

```bash
python models/train_model.py
```

This generates:

```text
models/model.pkl
models/metrics.json
```

## 5. Generate the analytical report

```bash
python reports/generate_report.py
```

## 6. GENERATE REPORT AND CHARTS 

```bash
python reports/generate_report.py --charts
```

---

# 🧪 MODULE VALIDATION

Individual modules can also be tested.

### Data Loader

```bash
python src/data_loader.py data/shop_data.csv
```

### Feature Engineering

```bash
python src/features.py
```

### Visualization

```bash
python src/visualize.py
```

### Utilities

```bash
python src/utils.py
```

---

# 📦 REQUIREMENTS

Typical dependencies include:

```text
Python 3.8+
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
```

Install everything using:

```bash
pip install -r requirements.txt
```

---

# 📈 EXPECTED PROJECT OUTPUTS

After successfully running the project, the following artifacts should be available:

```text
models/
├── model.pkl
└── metrics.json

reports/
├── sales_report.txt
└── figures/
    ├── chart_01.png
    ├── chart_02.png
    ├── chart_03.png
    ├── chart_04.png
    ├── chart_05.png
    ├── chart_06.png
    ├── chart_07.png
    └── chart_08.png
```

---

# 🧠 KEY DESIGN DECISIONS

## 1. Reusable ML Pipeline

Preprocessing and model training are combined into a single pipeline.

This prevents training/inference inconsistencies.

## 2. Leakage Prevention

Transformers are fitted only on appropriate training data.

This prevents test information from influencing model training.

## 3. Stratified Price Distribution

`price_bin` is used during splitting to maintain representative price tiers.

## 4. Consistent Feature Engineering

The same feature engineering logic is used during training and inference.

## 5. STATELESS FUNCTIONS 

Functions in `src/` are designed to accept DataFrames and return transformed DataFrames without unnecessary in-place mutation.

## 6. Model Persistence

The trained pipeline is stored using `joblib`, allowing the model to be reused without retraining.

## 7. Automated Reporting

Reports and visualizations can be regenerated from the dataset through a single command.

---

# 🔐 REPRODUCIBILITY

The project is designed to be reproducible.

Important reproducibility practices include:

* Fixed random states where applicable
* Explicit feature definitions
* Modular preprocessing
* Versioned requirements
* Saved model artifacts
* Saved evaluation metrics
* Automated report generation

A new user should be able to clone the repository, install dependencies, and reproduce the main project workflow.

---

# 📊 PROJECT DELIVERABLES

The final project provides:

### Data Analytics

* Clean transaction dataset
* Product analysis
* Category analysis
* Sales analysis
* Rating analysis
* Price analysis

### Machine Learning

* Feature engineering
* Preprocessing pipeline
* Random Forest regression model
* 5-fold cross-validation
* MAE
* RMSE
* R² evaluation

### Reporting

* Markdown report
* Text report
* 8 analytical charts
* Model metrics JSON

### DEPLOYMENT READINESS 

* Serialized model
* Reusable inference pipeline
* Modular source code

---

# 💡 BUSINESS INSIGHTS THIS PROJECT CAN SUPPORT

The ShopSmart analytics workflow can help answer questions such as:

* Which category generates the highest sales?
* Which products have the highest average prices?
* Which categories have the highest customer ratings?
* How does price vary across product categories?
* What is the relationship between units sold and price?
* Which categories contribute most to total revenue?
* What are the dominant price tiers?
* How accurately can product prices be predicted?

---

# 🔮 FUTURE IMPROVEMENTS

The current project provides a strong foundation, but several improvements can make it closer to a production-grade system.

## MACHINE LEARNING

* Compare Random Forest with XGBoost
* Compare Random Forest with Gradient Boosting
* Hyperparameter optimization
* Bayesian optimization
* Feature importance analysis
* SHAP explainability
* Prediction confidence intervals

## Data Improvements

* Use a real-world e-commerce dataset
* Increase dataset size
* Add customer demographics
* Add product inventory
* Add discount information
* Add competitor pricing
* Add product review text
* Add historical price changes

## Analytics Improvements

* Interactive Plotly dashboard
* Power BI dashboard
* Streamlit application
* Category-level drilldowns
* Real-time sales monitoring

## DEPLOYMENT IMPROVEMENT

The model could be deployed through:

```text
FastAPI
      ↓
REST API
      ↓
ML Prediction Service
```

or:

```text
Streamlit
      ↓
Interactive Web Application
      ↓
Saved ML Pipeline
```

---

# 🌐 POTENTIAL PRODUCTION ARCHITECTURE

A future production version could follow:

```text
E-Commerce Database
        │
        ▼
Data Ingestion
        │
        ▼
Data Validation
        │
        ▼
Feature Engineering
        │
        ▼
Feature Store
        │
        ├───────────────┐
        ▼               ▼
Analytics          ML Training
        │               │
        ▼               ▼
Dashboard         Model Registry
                        │
                        ▼
                   Prediction API
                        │
                        ▼
                 E-Commerce System
```

---

# 🧰 TECHNOLOGY STACK

| Technology       | Purpose                   |
| ---------------- | ------------------------- |
| Python           | Core programming language |
| Pandas           | Data manipulation         |
| NumPy            | Numerical computing       |
| Scikit-learn     | Machine learning          |
| Matplotlib       | Data visualization        |
| Seaborn          | Statistical visualization |
| Joblib           | Model serialization       |
| Jupyter Notebook | EDA and experimentation   |
| Git              | Version control           |
| GitHub           | Source-code hosting       |

---

# 🎓 SKILLS DEMONSTRATED

This project demonstrates practical knowledge of:

* Python Programming
* Data Cleaning
* Data Validation
* Pandas
* NumPy
* Exploratory Data Analysis
* Statistical Analysis
* Feature Engineering
* Categorical Encoding
* Feature Scaling
* Supervised Machine Learning
* Regression
* Random Forest
* Cross-Validation
* Model Evaluation
* Data Visualization
* Modular Python Development
* Model Serialization
* Automated Reporting
* Git/GitHub Project Organization

---

# 🏆 PORTFOLIO VALUE

ShopSmart DEMONSTRATES AN END-TO-END  workflow rather than only showing a machine learning algorithm.

The project covers the complete lifecycle:

```text
Raw Data
   ↓
Cleaning
   ↓
EDA
   ↓
Feature Engineering
   ↓
Preprocessing
   ↓
Model Training
   ↓
Cross-Validation
   ↓
Evaluation
   ↓
Model Saving
   ↓
Inference
   ↓
Automated Reporting
```

This makes it suitable as an **MCA AIML & Data Science portfolio project** because it demonstrates both data analytics and machine learning engineering practices.

---

# 📌 PROJECT SUMMARY

**ShopSmart** is a synthetic e-commerce analytics and machine learning project built around 800 transactions across 7 product categories.

The project transforms raw transaction data into meaningful analytical features and uses a **Random Forest Regression pipeline** to predict product prices.

THE MODEL currently achieves approximately:

```text
MAE  ≈ $11
RMSE ≈ $15
R²   ≈ 0.917
```

with approximately:

```text
5-Fold CV RMSE ≈ $18 ± $2
```

Beyond prediction, the project provides automated sales analysis, category-level insights, visualizations, reusable Python modules, model persistence, and reproducible reporting.

---

# 👨‍💻 AUTHOR

**Shreekanth A Guttedar**
POST GRADUATE 
MASTERS IN : ARTIFICIAL INTELLIGENCE & MACHINE LEARNING / DATA SCIENCE

### PROJECT FOCUS

```text
Data Analytics
Machine Learning
Predictive Analytics
E-Commerce Intelligence
Python
```

---

# ⭐ IF YOU FIND THIS PROJECT USEFUL

Consider giving the repository a ⭐ on GitHub.

This project is intended for **educational, academic, portfolio, and machine learning practice purposes**.
