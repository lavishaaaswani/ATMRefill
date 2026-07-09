import pandas as pd
import numpy as np
import os
from datetime import timedelta

print("Starting to generate realistic ATM transaction dataset...")

# Set seed for reproducibility
np.random.seed(42)

# --- CONFIGURATION ---
NUM_ATMS = 150
START_DATE = "2023-01-01"
END_DATE = "2024-12-31" # 2 years of data

# Generate Date Range
dates = pd.date_range(start=START_DATE, end=END_DATE)
total_days = len(dates)

# Define ATMs and assign them realistic attributes
atm_ids = [f"ATM_{str(i).zfill(3)}" for i in range(1, NUM_ATMS + 1)]

# Assign Location Types (Probabilities: Urban 50%, Regional 30%, Commercial 20%)
location_types = np.random.choice(
    ["Urban", "Residential", "Commercial"], 
    size=NUM_ATMS, 
    p=[0.5, 0.3, 0.2]
)

# Base withdrawal capacities and daily average transactions per ATM
# Urban: Big capacity, busy. Residential: Medium. Commercial: Huge peaks, drops at night (but we do daily so high capacity)
atm_bases = {}
for i, atm in enumerate(atm_ids):
    loc = location_types[i]
    if loc == "Urban":
        base_txn_count = np.random.randint(80, 150)
        daily_vol_base = 25000  # avg ₹25000 base per half-day chunk
    elif loc == "Commercial":
        base_txn_count = np.random.randint(100, 200)
        daily_vol_base = 35000
    else: # Residential
        base_txn_count = np.random.randint(40, 90)
        daily_vol_base = 15000
    
    atm_bases[atm] = {
        "location": loc,
        "base_txn_count": base_txn_count,
        "daily_vol_base": daily_vol_base,
        "capacity": np.random.choice([1500000, 2000000, 2500000]) # ATM holds ₹15L to ₹25L
    }

# --- GENERATE DATA ---
data = []
transaction_id_counter = 1

# Pre-calculate main Indian festivals (approximate dates for 2023-2024)
festivals_dates = pd.to_datetime([
    "2023-01-26", "2023-03-08", "2023-08-15", "2023-10-24", "2023-11-12", "2023-12-25",
    "2024-01-26", "2024-03-25", "2024-08-15", "2024-10-31", "2024-11-01", "2024-12-25"
])

print(f"Generating data across {NUM_ATMS} ATMs for {total_days} days...")

for date in dates:
    is_weekend = 1 if date.dayofweek >= 5 else 0
    is_festival = 1 if date in festivals_dates else 0
    is_salary_day = 1 if 1 <= date.day <= 5 else 0
    
    for atm in atm_ids:
        details = atm_bases[atm]
        
        # Calculate behavioral multipliers
        # 1. Weekend Effect
        weekend_mult = 1.3 if is_weekend else 1.0
        
        # 2. Salary Day Effect
        salary_mult = 1.5 if is_salary_day else 1.0
        
        # 3. Festival Effect
        festival_mult = 1.7 if is_festival else 1.0
        
        # 4. Location specific behaviors
        if details["location"] == "Commercial" and is_weekend:
            weekend_mult = 1.6 # Malls/Commercial areas get way busier on weekends
        if details["location"] == "Residential" and is_weekend:
            weekend_mult = 1.1 # Less extreme jump for strictly residential
            
        final_mult = weekend_mult * salary_mult * festival_mult
        
        # Determine number of transactions for the day
        daily_txns = int(details["base_txn_count"] * final_mult * np.random.uniform(0.85, 1.15))
        
        # Generate individual transactions
        for _ in range(daily_txns):
            # Transaction base is usually skewed right (lots of small withdraws, fewer big ones)
            # Use Gamma or LogNormal distribution for realistic financial transaction amounts
            amount = int(np.random.lognormal(mean=np.log(2000), sigma=0.8))
            
            # Snap to ATM realistic denominations (multiples of 100 or 500)
            amount = round(amount / 500) * 500
            
            # Bound amounts (₹500 min, ₹40000 max typically in India)
            if amount < 500: amount = 500
            if amount > 40000: amount = 40000
            
            # Random time during the day
            random_time = timedelta(hours=np.random.randint(0, 24), minutes=np.random.randint(0, 60))
            txn_timestamp = date + random_time
            
            data.append([
                f"TXN_{transaction_id_counter}",
                txn_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                atm,
                amount,
                details["location"],
                is_weekend,
                is_festival,
                is_salary_day
            ])
            transaction_id_counter += 1

# Create DataFrame
columns = [
    "Transaction_ID", "Timestamp", "ATM_ID", "Amount", 
    "Location_Type", "Weekend_Flag", "Festival_Flag", "Salary_Day_Flag"
]
df = pd.DataFrame(data, columns=columns)

# Save to CSV
os.makedirs("../data", exist_ok=True)
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/raw_transactions.csv")
df.to_csv(output_path, index=False)

print(f"✅ Dataset generation complete!")
print(f"Total Rows Generated: {len(df):,}")
print(f"File saved to: {output_path}")
print(f"Size approx: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
