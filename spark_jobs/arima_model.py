import pandas as pd
import numpy as np
import os
import glob
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def main():
    print("Initializing Time Series Forecasting (ARIMA)...")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(base_dir, "data/processed_atm_demand.csv")
    
    # PySpark saves as a directory containing partitioned CSVs. Find the actual CSV file.
    csv_files = glob.glob(os.path.join(processed_dir, "*.csv"))
    if not csv_files:
        print("Data not found. Please run PySpark preprocessing first.")
        return
        
    print(f"Loading data from {len(csv_files)} PySpark partitions...")
    df_list = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(df_list, ignore_index=True)
    
    # Prepare data
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(by=['ATM_ID', 'Date'])
    
    # We will pick ONE explicit ATM to demonstrate the ARIMA prediction evaluation
    target_atm = "ATM_001"
    atm_df = df[df['ATM_ID'] == target_atm].set_index('Date')
    
    if len(atm_df) < 50:
        print("Not enough history for ARIMA. Need at least 50 days.")
        return

    # Use just the Daily Total Withdrawal as the time series
    series = atm_df['Daily_Total_Withdrawal']
    
    # Train-test split (Last 14 days for testing)
    train, test = series[:-14], series[-14:]
    
    print(f"\nTraining ARIMA for {target_atm}...")
    # Fit ARIMA model, common parameter (p,d,q) = (5,1,0) representing basic lag dependencies
    model = ARIMA(train, order=(5, 1, 0))
    model_fit = model.fit()
    
    # Forecast
    forecast = model_fit.forecast(steps=len(test))
    
    # Evaluate
    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    
    print(f"ARIMA Model Evaluation on last 14 days:")
    print(f"MAE: ₹{mae:.2f}")
    print(f"RMSE: ₹{rmse:.2f}")
    
    print("\nNext 7-Day Future Forecast Generation for ALL ATMs...")
    
    # In a real environment, you'd loop through all unique ATMs and forecast the NEXT 7 unknown days.
    # Here is the blueprint loop:
    all_atms = df['ATM_ID'].unique()
    predictions = []
    
    # Loop over ALL ATMs
    for atm in all_atms:
        atm_series = df[df['ATM_ID'] == atm].set_index('Date')['Daily_Total_Withdrawal']
        
        # Fit on ALL available data
        model = ARIMA(atm_series, order=(5, 1, 0))
        model_fit = model.fit()
        
        # Predict 7 days into the future
        future_forecast = model_fit.forecast(steps=7)
        future_dates = pd.date_range(start=atm_series.index[-1] + pd.Timedelta(days=1), periods=7)
        
        for date, pred_val in zip(future_dates, future_forecast):
            predictions.append({
                "ATM_ID": atm,
                "Forecast_Date": date.strftime("%Y-%m-%d"),
                "Predicted_Demand": int(pred_val)
            })
            
    # Save predictions to CSV to be used by MongoDB/Dashboard
    pred_df = pd.DataFrame(predictions)
    output_path = os.path.join(base_dir, "data/arima_predictions.csv")
    pred_df.to_csv(output_path, index=False)
    print(f"\nGenerated future forecasts saved to {output_path}")
    print(pred_df.head(15))

if __name__ == "__main__":
    main()

