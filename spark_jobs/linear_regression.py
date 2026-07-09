from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
import os
import glob

def main():
    print("Initializing Spark ML Session...")
    spark = SparkSession.builder \
        .appName("ATM_ML_Forecasting") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Spark output from previous step is a directory, not a single file. So we use glob or point to the dir.
    processed_dir = os.path.join(base_dir, "data/processed_atm_demand.csv")

    if not os.path.exists(processed_dir):
         print("Processed data not found! Run preprocessing.py first.")
         return

    df = spark.read.csv(processed_dir, header=True, inferSchema=True)
    df = df.dropna()

    print("Preparing features for ML...")
    # Convert categorical string 'Location_Type' to numerical index
    indexer = StringIndexer(inputCol="Location_Type", outputCol="Location_Index")
    df = indexer.fit(df).transform(df)

    # Define the features to use for forecasting
    feature_columns = [
        "Day_of_Week", 
        "Month", 
        "Weekend_Flag", 
        "Salary_Day_Flag",
        "Location_Index",
        "Rolling_7_Day_Avg"
    ]

    assembler = VectorAssembler(inputCols=feature_columns, outputCol="raw_features")
    feature_df = assembler.transform(df)

    # Scale the features
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=False)
    scalerModel = scaler.fit(feature_df)
    final_df = scalerModel.transform(feature_df)

    # Split data chronologically (or randomly for standard ML)
    # We will use random split for regression
    train_data, test_data = final_df.randomSplit([0.8, 0.2], seed=42)

    print("--- 1. Training Linear Regression Model ---")
    lr = LinearRegression(featuresCol="features", labelCol="Daily_Total_Withdrawal")
    lr_model = lr.fit(train_data)
    
    lr_predictions = lr_model.transform(test_data)
    
    evaluator_rmse = RegressionEvaluator(labelCol="Daily_Total_Withdrawal", predictionCol="prediction", metricName="rmse")
    evaluator_mae = RegressionEvaluator(labelCol="Daily_Total_Withdrawal", predictionCol="prediction", metricName="mae")
    
    lr_rmse = evaluator_rmse.evaluate(lr_predictions)
    lr_mae = evaluator_mae.evaluate(lr_predictions)
    
    print(f"Linear Regression -> RMSE: ₹{lr_rmse:.2f} | MAE: ₹{lr_mae:.2f}")

    print("--- 2. Training Random Forest Regression Model ---")
    rf = RandomForestRegressor(featuresCol="features", labelCol="Daily_Total_Withdrawal", numTrees=50)
    rf_model = rf.fit(train_data)
    
    rf_predictions = rf_model.transform(test_data)
    
    rf_rmse = evaluator_rmse.evaluate(rf_predictions)
    rf_mae = evaluator_mae.evaluate(rf_predictions)
    
    print(f"Random Forest -> RMSE: ₹{rf_rmse:.2f} | MAE: ₹{rf_mae:.2f}")

    print("\nSample Forecast vs Actual (Random Forest):")
    rf_predictions.select("ATM_ID", "Date", "Daily_Total_Withdrawal", "prediction").show(5)

    spark.stop()

if __name__ == "__main__":
    main()
