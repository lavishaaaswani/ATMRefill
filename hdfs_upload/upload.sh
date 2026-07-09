#!/bin/bash

# ATM Cash Refill Requirement Forecasting
# Script to upload raw transaction data to Hadoop HDFS

echo "Starting HDFS Upload Process..."

# 1. Ensure Hadoop is running
# start-dfs.sh
# start-yarn.sh

# 2. Create the target directory in HDFS
echo "Creating /atm/raw_transactions directory in HDFS..."
hdfs dfs -mkdir -p /atm/raw_transactions/

# 3. Upload the dataset
echo "Uploading data/raw_transactions.csv to HDFS..."
hdfs dfs -put -f ../data/raw_transactions.csv /atm/raw_transactions/

# 4. Verify upload
echo "Verification of uploaded files:"
hdfs dfs -ls /atm/raw_transactions/

echo "Upload Complete. You can now run the Apache Hive table creation script."
