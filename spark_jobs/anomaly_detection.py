#!/usr/bin/env python3
import pandas as pd
import numpy as np
import os
import glob
from sklearn.ensemble import IsolationForest
from pymongo import MongoClient
import warnings
warnings.filterwarnings("ignore")

def main():
    print("Initiating Anomaly/Fraud Detection (Isolation Forest)...")
    
    # 1. Load Data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(base_dir, "data/processed_atm_demand.csv")
    csv_files = glob.glob(os.path.join(processed_dir, "*.csv"))
    
    if not csv_files:
        print("Data not found. Please run PySpark preprocessing first.")
        return
        
    print(f"Loading data from {len(csv_files)} PySpark partitions...")
    df_list = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(df_list, ignore_index=True)
    
    # 2. Train Isolation Forest
    # We look for anomalies in volume using the calendar flags as context!
    # This teaches the AI that weekends and salary days are *supposed* to be higher
    features = ['Daily_Total_Withdrawal', 'Daily_Transaction_Count', 'Weekend_Flag', 'Salary_Day_Flag']
    print("Training Isolation Forest on contextual historical data...")
    
    # contamination=0.01 means we expect roughly 1% of days to be highly anomalous
    model = IsolationForest(contamination=0.01, random_state=42)
    df['Anomaly_Score'] = model.fit_predict(df[features])
    
    # Extract just the anomalies (-1 means anomaly, 1 means normal)
    anomalies = df[df['Anomaly_Score'] == -1].copy()
    
    print(f"Detected {len(anomalies)} true, contextual anomalies out of {len(df)} total records.")
    
    # Format dates
    anomalies.loc[:, 'Date'] = pd.to_datetime(anomalies['Date']).dt.strftime('%Y-%m-%d')
    
    # 3. Store to MongoDB
    try:
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
        client.server_info()
    except Exception as e:
        print("Failed to connect to MongoDB. Is it running?")
        return
        
    db = client["atm_analytics"]
    anomalies_collection = db["anomalies"]
    
    # Clear old
    anomalies_collection.drop()
    
    # Insert
    records = anomalies[['ATM_ID', 'Date', 'Daily_Total_Withdrawal', 'Daily_Transaction_Count']].to_dict('records')
    
    if records:
        anomalies_collection.insert_many(records)
        print(f"Successfully inserted {len(records)} anomaly alerts into MongoDB (atm_analytics.anomalies)")
        
    print("\n✅ Security Matrix Updated for Dashboard!")

if __name__ == "__main__":
    main()
