import pandas as pd
from pymongo import MongoClient
import os
import json

def main():
    print("Initiating MongoDB Storage and Decision Engine...")
    
    # Connect to MongoDB
    try:
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
        # Force a call to check if MongoDB is alive
        client.server_info()
    except Exception as e:
        print(f"Failed to connect to MongoDB: {e}")
        print("Please ensure MongoDB is running (e.g. `brew services start mongodb-community`)")
        return

    db = client["atm_analytics"]
    predictions_collection = db["predictions"]
    
    # We will overwrite old predictions for the sake of the demo
    predictions_collection.drop()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pred_file = os.path.join(base_dir, "data/arima_predictions.csv")

    if not os.path.exists(pred_file):
        print(f"Error: {pred_file} not found. Run arima_model.py first.")
        return

    df = pd.read_csv(pred_file)
    
    # ATM Capacities Map (Mirroring generate_data.py logic roughly)
    # Re-assigning random capacities if missing, but in a real system this comes from static ATM metadata
    import numpy as np
    np.random.seed(42) # so they match
    unique_atms = df['ATM_ID'].unique()
    capacities = {atm: np.random.choice([1500000, 2000000, 2500000]) for atm in unique_atms}
    current_cash = {atm: np.random.randint(200000, int(capacities[atm] * 0.9)) for atm in unique_atms}

    records = []
    print("Applying Decision Engine Rules...")
    for index, row in df.iterrows():
        atm = row['ATM_ID']
        pred_demand = row['Predicted_Demand']
        date = row['Forecast_Date']
        
        capacity = capacities[atm]
        remaining = current_cash[atm]
        
        # 1. Decision Logic: Is refill required?
        # If the remaining cash minus predicted demand drops below 20% of capacity, refill it.
        # Alternatively, the prompt rule: If predicted withdrawal > 80% of ATM capacity -> refill.
        # Let's use combination: We project the drop.
        projected_balance = remaining - pred_demand
        
        # Rule: If prediction itself is wildly high OR projected balance is very low
        refill_required = bool((pred_demand > (capacity * 0.8)) or (projected_balance < (capacity * 0.2)))
        
        # 2. Risk Scoring Logic
        # Calculate Volatility proxy (if demand prediction is > 50% capacity -> high risk of emptying fast)
        if projected_balance < 0:
            risk = "CRITICAL"
        elif projected_balance < (capacity * 0.15):
            risk = "HIGH"
        elif projected_balance < (capacity * 0.4):
            risk = "MEDIUM"
        else:
            risk = "LOW"
            
        record = {
            "ATM_ID": atm,
            "Date": date,
            "Predicted_Withdrawal": int(pred_demand),
            "ATM_Capacity": int(capacity),
            "Current_Cash": int(remaining),
            "Projected_Balance": int(projected_balance),
            "Risk_Level": risk,
            "Refill_Required": refill_required
        }
        records.append(record)

    # Bulk Insert to MongoDB
    if records:
        predictions_collection.insert_many(records)
        print(f"Successfully inserted {len(records)} prediction records into MongoDB (atm_analytics.predictions)")
        
    print("Sample Output stored in Mongo:")
    sample = records[0]
    sample['_id'] = str(sample['_id']) # Convert ObjectId to string for printing
    print(json.dumps(sample, indent=2))
    
    print("\n✅ System Ready for Dashboard!")

if __name__ == "__main__":
    main()
