from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date, sum as _sum, dayofweek, month, avg, count
from pyspark.sql.window import Window
import os

def main():
    print("Initializing Spark Session...")
    # Initialize Spark
    spark = SparkSession.builder \
        .appName("ATM_Feature_Engineering") \
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
        .getOrCreate()
        
    spark.sparkContext.setLogLevel("ERROR")

    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, "data/raw_transactions.csv")
    output_path = os.path.join(base_dir, "data/processed_atm_demand.csv")

    if not os.path.exists(input_path):
        print(f"Error: Could not find {input_path}. Run generate_data.py first.")
        return

    print("Loading raw data into PySpark...")
    df = spark.read.csv(input_path, header=True, inferSchema=True)
    
    # 1. DATA PREPROCESSING
    # Clean missing values
    df = df.dropna()
    
    # Convert Timestamp to Date
    df = df.withColumn("Date", to_date(col("Timestamp")))

    # 2. FEATURE ENGINEERING & AGGREGATION
    print("Aggregating daily withdrawal demand per ATM...")
    
    # Group by ATM and Date
    daily_df = df.groupBy("ATM_ID", "Date", "Location_Type").agg(
        _sum("Amount").alias("Daily_Total_Withdrawal"),
        count("Transaction_ID").alias("Daily_Transaction_Count")
    )
    
    # Extract time-based features from Date
    # PySpark dayofweek returns 1 (Sunday) to 7 (Saturday)
    # So Weekend is 1 or 7
    daily_df = daily_df.withColumn("Day_of_Week", dayofweek(col("Date")))
    daily_df = daily_df.withColumn("Month", month(col("Date")))
    
    # Add Boolean flags for Weekend
    daily_df = daily_df.withColumn(
        "Weekend_Flag", 
        (col("Day_of_Week").isin([1, 7])).cast("int")
    )
    
    # Festival and Salary flags are derived from Date logically 
    # (simplifying by grabbing it from original dataframe isn't safe post-groupby without max/min, 
    # but we can deduce salary days easily)
    daily_df = daily_df.withColumn(
        "Salary_Day_Flag", 
        ((col("Date").substr(9, 2).cast("int") >= 1) & (col("Date").substr(9, 2).cast("int") <= 5)).cast("int")
    )

    print("Calculating rolling averages (7-day historical demand)...")
    # Define a window to calculate rolling averages per ATM
    # Ordered by date, looking 7 days back
    # Convert Date to timestamp cast to long to use seconds for range (1 day = 86400 seconds)
    # For simplicity in testing without full unix_timestamp, we'll use rowsBetween for a sequential ordered dataset
    windowSpec = Window.partitionBy("ATM_ID").orderBy("Date").rowsBetween(-7, -1)
    
    daily_df = daily_df.withColumn(
        "Rolling_7_Day_Avg", 
        avg("Daily_Total_Withdrawal").over(windowSpec)
    )
    
    # Fill nulls from the rolling average (first 7 days) with the current day's withdrawal
    daily_df = daily_df.fillna({"Rolling_7_Day_Avg": 0})

    # Show some insights (EDA)
    print("--- Exploratory Data Analysis (Sample) ---")
    daily_df.groupBy("Location_Type").agg(avg("Daily_Total_Withdrawal").alias("Avg_Demand_by_Loc")).show()
    daily_df.groupBy("Weekend_Flag").agg(avg("Daily_Total_Withdrawal").alias("Avg_Demand_Weekend_Vs_Weekday")).show()

    print("Saving processed features...")
    # Write to a single CSV for easy pandas usage by the ML layer 
    daily_df.repartition(1).write.csv(output_path, header=True, mode="overwrite")
    print(f"Processed dataset saved to {output_path}")

    spark.stop()

if __name__ == "__main__":
    main()
