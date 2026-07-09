# ATM Cash Refill Requirement Forecasting

> An end-to-end Big Data analytics pipeline that forecasts ATM cash demand, detects anomalous withdrawal patterns, and drives intelligent refill decisions through an interactive operations dashboard.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5-E25A1C?style=flat&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![MongoDB](https://img.shields.io/badge/MongoDB-NoSQL-47A248?style=flat&logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)

---

## Overview

Managing cash logistics across ATM networks is costly and error-prone when driven by static thresholds. Machines either hold idle cash or run dry during demand spikes — both outcomes hurt operations and customer experience.

This project addresses that gap with a **horizontally scalable Big Data pipeline** that:

- Processes **millions of simulated ATM transactions** using **PySpark**
- Forecasts **7-day cash demand** per machine with **ARIMA** time-series modeling
- Detects **context-aware fraud anomalies** using **Isolation Forest**
- Applies a **refill decision engine** with multi-tier risk scoring
- Surfaces insights through a **Streamlit + Plotly** operations dashboard backed by **MongoDB**

> **Note:** Real ATM transaction data is confidential. This repository uses a behavior-based data simulator that models salary-day surges, weekend patterns, festival spikes, and location-type differences (Urban, Residential, Commercial).

---

## Key Features

| Capability | Description |
|---|---|
| **Distributed ETL** | PySpark aggregation compresses raw transaction logs into daily per-ATM features |
| **Time-Series Forecasting** | ARIMA `(5,1,0)` generates 7-day withdrawal forecasts for all ATMs |
| **Anomaly Detection** | Isolation Forest flags statistically unusual activity while accounting for calendar context |
| **Refill Decision Engine** | Translates predictions into actionable refill alerts with CRITICAL / HIGH / MEDIUM / LOW risk tiers |
| **Operations Dashboard** | Three-tab Streamlit UI for forecasts, security alerts, and exploratory analytics |
| **Big Data Stack** | Optional HDFS ingestion and Hive external tables for cluster-scale deployments |

---

## Architecture

```mermaid
graph LR
    A[Simulated Transaction Data] -->|CSV| B[PySpark Preprocessing]
    B --> C[Feature Engineering]
    C --> D[ARIMA Forecasting]
    C --> E[Isolation Forest]
    D --> F[Refill Decision Engine]
    F --> G[(MongoDB)]
    E --> G
    G --> H[Streamlit Dashboard]

    A -.->|Optional| I[(HDFS)]
    I -.-> J[Apache Hive]
```

**Data flow**

1. **Ingestion** — Generate or load raw transaction CSVs (`Transaction_ID`, `Timestamp`, `ATM_ID`, `Amount`, location & calendar flags).
2. **Processing** — PySpark cleans, aggregates, and engineers rolling/lag features at daily granularity.
3. **Modeling** — ARIMA forecasts demand; Isolation Forest audits withdrawal velocity against contextual flags.
4. **Storage** — Predictions, risk scores, and anomalies are written to MongoDB collections.
5. **Visualization** — Streamlit reads from MongoDB (with CSV fallback) to render live operational views.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data Generation | Python, NumPy, Pandas |
| Distributed Processing | Apache PySpark 3.5 |
| Machine Learning | Statsmodels (ARIMA), scikit-learn (Isolation Forest), Spark MLlib (Linear Regression baseline) |
| Storage | MongoDB, Apache Hive (optional), HDFS (optional) |
| Visualization | Streamlit, Plotly Express |
| Language | Python 3.9+ |

---

## Project Structure

```
atmrefill/
├── data/                          # Generated and processed datasets
├── spark_jobs/
│   ├── generate_data.py           # Realistic ATM transaction simulator
│   ├── preprocessing.py           # PySpark ETL & feature engineering
│   ├── linear_regression.py       # Spark MLlib baseline model
│   ├── arima_model.py             # ARIMA time-series forecasting
│   └── anomaly_detection.py       # Isolation Forest fraud detection
├── mongodb/
│   └── store_predictions.py       # Decision engine + MongoDB ingestion
├── dashboard/
│   └── app.py                     # Streamlit operations dashboard
├── hive_queries/
│   └── create_tables.hql          # Hive DDL for external tables
├── hdfs_upload/
│   └── upload.sh                  # HDFS data upload script
├── scripts/                       # Utility scripts
├── requirements.txt
└── README.md
```

---

## Prerequisites

- **Python 3.9+**
- **Java 8 or 11** (required by Apache Spark)
- **MongoDB** running locally on `mongodb://localhost:27017/`
- *(Optional)* Hadoop HDFS + Hive for cluster deployment

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/atmrefill.git
cd atmrefill

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

**Start MongoDB** (macOS with Homebrew):

```bash
brew services start mongodb-community
```

---

## Usage

Run the pipeline in order from the project root:

### Step 1 — Generate simulated transaction data

```bash
python spark_jobs/generate_data.py
```

Produces `data/raw_transactions.csv` with millions of rows across 150 ATMs over a 2-year window.

### Step 2 — PySpark preprocessing & feature engineering

```bash
python spark_jobs/preprocessing.py
```

Aggregates raw logs into daily withdrawal totals with `Weekend_Flag`, `Salary_Day_Flag`, and location metadata. Output: `data/processed_atm_demand.csv/`.

### Step 3 — ARIMA forecasting

```bash
python spark_jobs/arima_model.py
```

Trains ARIMA models per ATM and writes 7-day forecasts to `data/arima_predictions.csv`. Reports MAE and RMSE on a held-out evaluation window.

### Step 4 — Anomaly detection

```bash
python spark_jobs/anomaly_detection.py
```

Runs Isolation Forest (`contamination=0.01`) using contextual calendar features and stores flagged anomalies in MongoDB.

### Step 5 — Decision engine & MongoDB storage

```bash
python mongodb/store_predictions.py
```

Applies refill rules, assigns risk tiers, and bulk-inserts records into `atm_analytics.predictions`.

### Step 6 — Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Open **http://localhost:8501** in your browser.

---

## Dashboard

The Streamlit application provides three operational views:

| Tab | Purpose |
|---|---|
| **Cash Operations & Forecasts** | KPI metrics, urgent refill alerts, and demand trend charts |
| **Security & Fraud Anomalies** | ATM-level anomaly table for hardware / fraud review |
| **Exploratory Data Analysis** | Location demographics, calendar periodicity, and volatility rankings |

The dashboard connects to MongoDB by default and falls back to `data/arima_predictions.csv` if the database is unavailable.

---

## Optional: Hadoop / Hive Deployment

For cluster-scale ingestion:

```bash
# Upload raw data to HDFS
cd hdfs_upload && bash upload.sh

# Create Hive external table
hive -f hive_queries/create_tables.hql
```

---

## Model Highlights

### ARIMA Forecasting
- Order: `(5, 1, 0)` — captures autoregressive lag dependencies with first-order differencing
- Output: 7-day integer demand forecast per ATM
- Evaluation: MAE and RMSE on the last 14 days of held-out data

### Isolation Forest Anomaly Detection
- Features: `Daily_Total_Withdrawal`, `Daily_Transaction_Count`, `Weekend_Flag`, `Salary_Day_Flag`
- Contamination: `0.01` (top ~1% of statistically unexplained events)
- Distinguishes legitimate calendar spikes from suspicious withdrawal surges

### Refill Decision Rules
- **Refill required** when predicted demand exceeds 80% of ATM capacity, or projected balance drops below 20%
- **Risk tiers**: CRITICAL → HIGH → MEDIUM → LOW based on projected remaining cash

---

## Sample Output

```
ARIMA Model Evaluation on last 14 days:
MAE: ₹12,450.00
RMSE: ₹15,820.00

Detected 1,095 true, contextual anomalies out of 109,500 total records.
Successfully inserted 1,050 prediction records into MongoDB (atm_analytics.predictions)
```

---

## Academic Context

Developed as a **Big Data Analytics** capstone project (BITE411L) at **Vellore Institute of Technology**, demonstrating mastery of distributed processing, NoSQL storage, time-series forecasting, and anomaly detection in a unified financial operations pipeline.

---

## Future Enhancements

- [ ] Deep learning models (LSTM / Prophet) for seasonal pattern capture
- [ ] Real-time streaming ingestion via Apache Kafka
- [ ] Multi-city routing optimization for armored cash transit
- [ ] REST API layer for integration with bank core systems
- [ ] Automated email / SMS alerts for CRITICAL-risk ATMs

---

## License

This project is released for **educational and research purposes**. Simulated data only — not intended for production banking use without proper security review and compliance validation.

---


