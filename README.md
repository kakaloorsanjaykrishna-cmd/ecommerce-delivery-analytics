# E-Commerce Delivery Analytics

### End-to-End Data Analytics and Machine Learning Platform for Delivery Performance Optimization

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-orange" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Status-Completed-success" alt="Status"/>
</p>

---

## 📌 Project Overview

E-Commerce Delivery Analytics is an end-to-end data analytics and machine learning project designed to analyze e-commerce delivery operations, identify delivery performance patterns, and predict potential delivery delays.

The platform transforms raw e-commerce transaction data into meaningful business insights through data preprocessing, exploratory data analysis, statistical testing, machine learning, and interactive visualization.

It helps understand delivery efficiency, evaluate regional performance, identify factors associated with delays, and estimate delivery risks using predictive models.

## 🎯 Business Objectives

- Analyze overall e-commerce delivery performance.
- Measure on-time and delayed delivery rates.
- Identify geographical variations in delivery performance.
- Understand monthly order and delivery trends.
- Analyze the relationship between product, payment, and delivery characteristics.
- Predict potential delivery delays using machine learning.
- Estimate delivery duration using regression models.
- Present business insights through interactive dashboards.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Statistical Analysis | SciPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Persistence | Joblib |
| Interactive Dashboard | Streamlit |
| Excel Reporting | Microsoft Excel, OpenPyXL, XlsxWriter |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## 🏗️ Project Architecture

```text
                    E-COMMERCE DATA
                           |
                           v
                   DATA INGESTION
                           |
                           v
                  DATA VALIDATION
                           |
                           v
                  DATA PREPROCESSING
                           |
                           v
                 FEATURE ENGINEERING
                           |
             +-------------+-------------+
             |                           |
             v                           v
      EXPLORATORY DATA              STATISTICAL
         ANALYSIS                    ANALYSIS
             |                           |
             +-------------+-------------+
                           |
                           v
                  MACHINE LEARNING
                     /         \
                    /           \
                   v             v
           DELAY PREDICTION  DELIVERY TIME
             CLASSIFICATION  REGRESSION
                    \           /
                     \         /
                      v       v
                  MODEL EVALUATION
                           |
                           v
                 INTERACTIVE STREAMLIT
                      DASHBOARD
                           |
                           v
                  EXCEL REPORTING
```

## 📂 Project Structure

```text
ecommerce-delivery-analytics/
│
├── config/
│   └── config.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│
├── src/
│   ├── data_ingestion/
│   │   ├── load_data.py
│   │   └── validate_data.py
│   │
│   ├── preprocessing/
│   │   ├── data_cleaning.py
│   │   ├── missing_values.py
│   │   └── outlier_detection.py
│   │
│   ├── features/
│   │   └── feature_engineering.py
│   │
│   ├── analysis/
│   │   ├── descriptive_statistics.py
│   │   ├── correlation_analysis.py
│   │   ├── hypothesis_testing.py
│   │   └── delivery_analysis.py
│   │
│   ├── models/
│   │   ├── delivery_delay_prediction.py
│   │   └── delivery_time_prediction.py
│   │
│   ├── visualization/
│   │   └── delivery_visualizations.py
│   │
│   └── deployment/
│       └── dashboard.py
│
├── reports/
│   ├── classification/
│   ├── visualizations/
│   └── excel/
│
├── models/
│   ├── classification/
│   └── regression/
│
├── tests/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## 📊 Dataset

**Dataset:** Brazilian E-Commerce Public Dataset by Olist

The project uses publicly available Brazilian e-commerce data containing information about customers, orders, products, sellers, payments, reviews, and delivery operations.

**Dataset source:** [Olist Brazilian E-Commerce Dataset – Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

### Dataset Information

| Attribute | Value |
|---|---:|
| Processed Orders | 96,470 |
| Processed Features | 33 |
| Original CSV Files | 9 |
| Delayed Orders | 7,826 |
| On-Time Orders | 88,644 |

### Important Features

- Order information and timestamps
- Customer location and state
- Product and seller information
- Payment value and installments
- Freight charges
- Estimated delivery date
- Actual delivery date
- Delivery duration
- Delivery variance
- Delay classification

## 🔍 Data Analytics and Exploration

The project includes multiple analytical workflows:

### 1. Data Preprocessing
- Dataset loading and validation
- Missing-value analysis
- Data cleaning
- Outlier detection
- Data type conversion
- Feature preparation

### 2. Feature Engineering
Created additional features to support business analysis and predictive modeling:

- Actual delivery duration
- Estimated delivery duration
- Delivery variance
- Delivery delay indicator
- Purchase year and month
- Purchase weekday and hour
- Weekend indicator
- Quarterly purchase information

### 3. Exploratory Data Analysis

- Overall delivery performance
- Monthly order trends
- State-wise delivery analysis
- Delivery duration distribution
- Delay category analysis
- Correlation analysis

### 4. Statistical Analysis

- Descriptive statistics
- Pearson correlation
- Spearman correlation
- Shapiro-Wilk normality test
- Kruskal-Wallis test
- Mann-Whitney U test

## 🤖 Machine Learning Models

Two machine learning tasks were implemented.

### 1. Delivery Delay Prediction — Classification

**Objective:** Predict whether an order is likely to be delayed.

Models evaluated:

- Logistic Regression
- Random Forest
- XGBoost

**Best model:** XGBoost

#### Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 85.92% |
| Precision | 28.82% |
| Recall | 50.00% |
| F1-Score | 36.56% |
| ROC-AUC | 79.00% |
| PR-AUC | 30.32% |

The model achieved a ROC-AUC of 0.79 on the test dataset. Its precision and recall indicate that further tuning is needed before operational use.

### 2. Delivery Time Prediction — Regression

**Objective:** Estimate delivery duration in days.

Models evaluated:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

**Best model:** XGBoost Regressor

#### Test Performance

| Metric | Result |
|---|---:|
| MAE | 4.9142 days |
| RMSE | 7.7480 days |
| R² Score | 0.3079 |

The XGBoost regression model performed best among the evaluated models.

## 📈 Business Insights

Based on the processed dataset:

| KPI | Result |
|---|---:|
| Total Orders | 96,470 |
| On-Time Orders | 88,644 |
| Delayed Orders | 7,826 |
| On-Time Delivery Rate | 91.89% |
| Delivery Delay Rate | 8.11% |
| Average Actual Delivery Time | 12.56 days |
| Average Estimated Delivery Time | 23.74 days |

### Regional Delivery Performance

| State | Delay Rate |
|---|---:|
| São Paulo (SP) | 5.89% |
| Rio de Janeiro (RJ) | 13.47% |
| Minas Gerais (MG) | 5.61% |
| Rio Grande do Sul (RS) | 7.15% |
| Paraná (PR) | 5.00% |
| Bahia (BA) | 14.04% |

These results highlight differences in delivery performance across regions and provide opportunities for further logistics investigation.

## 📊 Interactive Streamlit Dashboard

The project includes an interactive Streamlit dashboard with five sections:

1. **Overview** – Key business KPIs and delivery summaries.
2. **Delivery Analysis** – Delivery trends and regional performance.
3. **Data Visualization** – Interactive charts and analytical visualizations.
4. **Model Performance** – Classification and regression evaluation.
5. **Delivery Prediction** – Interface for exploring delivery delay predictions.

## 🚀 Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/kakaloorsanjaykrishna-cmd/ecommerce-delivery-analytics.git
cd ecommerce-delivery-analytics
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Download the dataset

Download the Olist dataset from Kaggle and place the original CSV files inside:

```text
data/raw/
```

### 6. Run the Streamlit dashboard

```bash
python -m streamlit run src/deployment/dashboard.py
```

Open the local URL displayed in your terminal to access the dashboard.

**Note:** The repository may exclude datasets and trained model files because of their size. Download or regenerate these assets before running modules that depend on them.

## 📁 Project Outputs

The project generates:

- Processed delivery feature dataset
- Descriptive statistics reports
- Correlation analysis reports
- Hypothesis testing results
- Delivery performance reports
- Classification model evaluation
- Regression model evaluation
- Feature importance reports
- Visualization charts
- Excel analytics workbooks
- Serialized machine learning models

## 🔮 Future Enhancements

- Real-time delivery tracking integration
- Advanced feature engineering
- Hyperparameter optimization
- Model explainability using SHAP
- Improved recall and precision for delay prediction
- Automated model monitoring and drift detection
- Cloud deployment
- REST API for prediction services
- Database integration
- Advanced logistics optimization

## 🎓 Learning Outcomes

Through this project, I explored and implemented:

- End-to-end data science workflows
- Data cleaning and feature engineering
- Exploratory and statistical data analysis
- Classification and regression modeling
- Machine learning evaluation
- Interactive dashboard development
- Business-oriented analytical reporting
- Git and GitHub project management

## 👨‍💻 Author

**Sanjay Krishna**

B.Tech – Computer Science and Engineering

GitHub: [@kakaloorsanjaykrishna-cmd](https://github.com/kakaloorsanjaykrishna-cmd)

Project Repository: [E-Commerce Delivery Analytics](https://github.com/kakaloorsanjaykrishna-cmd/ecommerce-delivery-analytics)

---

<p align="center">
  <b>Turning E-Commerce Data into Actionable Delivery Insights.</b>
</p>
