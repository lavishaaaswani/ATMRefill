-- Hive query to create external table for the raw transaction dataset
-- This query assumes the CSV file is uploaded to an HDFS path like '/atm/raw_transactions/'

CREATE DATABASE IF NOT EXISTS atm_analytics;
USE atm_analytics;

-- Drop table if exists to allow clean re-runs
DROP TABLE IF EXISTS raw_transactions;

-- Create external table mapping to our generated dataset
CREATE EXTERNAL TABLE raw_transactions (
    Transaction_ID STRING,
    Timestamp STRING,
    ATM_ID STRING,
    Amount DOUBLE,
    Location_Type STRING,
    Weekend_Flag INT,
    Festival_Flag INT,
    Salary_Day_Flag INT
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/atm/raw_transactions/'
TBLPROPERTIES ('skip.header.line.count'='1');

-- Example Query 1: Count transactions
-- SELECT COUNT(*) FROM raw_transactions;

-- Example Query 2: Get Average Withdrawal by Area
-- SELECT Location_Type, AVG(Amount) FROM raw_transactions GROUP BY Location_Type;
