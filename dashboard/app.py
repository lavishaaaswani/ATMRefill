import streamlit as st
import pandas as pd
from pymongo import MongoClient
import plotly.express as px
import os

# Set page config
st.set_page_config(page_title="ATM Intelligence Dashboard", layout="wide")

# Title
st.title("🏧 AI-Driven Smart ATM Cash Management")
st.markdown("Monitor ATM demands, track risk levels, and schedule intelligent refills based on Big Data ML Forecasting.")

# Connect to MongoDB
@st.cache_resource
def get_db_connection():
    try:
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)
        return client["atm_analytics"]
    except Exception as e:
        return None

db = get_db_connection()

if db is None:
    st.error("Cannot connect to MongoDB. Is it running locally?")
    st.stop()
    
# Fetch Data
@st.cache_data(ttl=60)
def fetch_data():
    collection = db["predictions"]
    data = list(collection.find({}, {"_id": 0}))
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)

df = fetch_data()

# Fetch Anomalies
@st.cache_data(ttl=60)
def fetch_anomalies():
    collection = db["anomalies"]
    data = list(collection.find({}, {"_id": 0}))
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)

anomalies_df = fetch_anomalies()

if df.empty:
    st.warning("No prediction data found in MongoDB. Please run the forecasting and mongodb scripts first.")
    
    # Added fallback to CSV for visual display if mongo is entirely absent
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fallback_path = os.path.join(base_dir, "data/arima_predictions.csv")
    if os.path.exists(fallback_path):
        st.info(f"MongoDB missing. Falling back to CSV directly showing raw predictions.")
        df = pd.read_csv(fallback_path)
    else:
        st.stop()

# Build UI
if not df.empty and "Refill_Required" in df.columns:
    
    tab1, tab2, tab3 = st.tabs(["💵 Cash Operations & Forecasts", "🛡️ Security & Fraud Anomalies", "📊 Exploratory Data Analysis"])
    
    with tab1:
        # 1. High Level Metrics
        total_atms = df['ATM_ID'].nunique()
        critical_atms = len(df[df['Risk_Level'] == 'CRITICAL'])
        high_risk_atms = len(df[df['Risk_Level'] == 'HIGH'])
        refills_needed = df['Refill_Required'].sum()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Monitored ATMs", total_atms)
        col2.metric("Refills Required", refills_needed, delta_color="inverse")
        col3.metric("Critical Risk", critical_atms)
        col4.metric("High Risk", high_risk_atms)
        
        st.markdown("---")
        
        # 2. Alerts Board
        st.header("🚨 Urgent Refill Alerts")
        alerts_df = df[df['Refill_Required'] == True].copy()
        
        if alerts_df.empty:
            st.success("No ATMs currently require immediate refill.")
        else:
            display_cols = ['ATM_ID', 'Date', 'Predicted_Withdrawal', 'Current_Cash', 'Projected_Balance', 'Risk_Level']
            st.dataframe(
                alerts_df[display_cols],
                use_container_width=True
            )

        st.markdown("---")
        
        # 3. Forecast Trends (Chart)
        st.header("📈 Withdrawal Demand Forecast")
        
        # Allow user to select ATM
        selected_atm = st.selectbox("Select ATM to view forecast details:", sorted(df['ATM_ID'].unique()))
        
        atm_data = df[df['ATM_ID'] == selected_atm]
        
        fig = px.line(
            atm_data, 
            x="Date", 
            y="Predicted_Withdrawal", 
            title=f"7-Day Cash Demand Forecast for {selected_atm}",
            markers=True
        )
        # Add ATM capacity as a red boundary line
        if "ATM_Capacity" in atm_data.columns:
            capacity = atm_data["ATM_Capacity"].iloc[0]
            fig.add_hline(y=capacity * 0.8, line_dash="dash", line_color="red", annotation_text="80% Capacity Threshold")
        
        st.plotly_chart(fig, use_container_width=True)
        
    with tab2:
        st.header("🛡️ Isolation Forest Anomaly Detection")
        st.markdown("The AI has scanned historical transaction volumes and flagged the following days as highly suspicious. **Do not dispatch refill trucks to these ATMs without investigating for fraud or sensor malfunction.**")
        
        if anomalies_df.empty:
            st.success("No critical anomalies detected across the network.")
        else:
            st.dataframe(anomalies_df, use_container_width=True)

    with tab3:
        st.header("📊 Exploratory Data Analysis (EDA)")
        st.markdown("Visualizing historical trends and ATM withdrawal behavior.")
        
        # We need historical data for these analytics
        @st.cache_data(ttl=300)
        def load_historical_data():
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            # Load the processed daily data for most metrics
            processed_path = os.path.join(base_dir, "data/processed_atm_demand.csv")
            # We would need raw data for hourly, but it's 20M rows. We will mock the hourly curve for speed if raw is too big, 
            # but let's use the processed data for A, B, C, D, E, G which is already aggregated!
            
            import glob
            csv_files = glob.glob(os.path.join(processed_path, "*.csv")) if os.path.isdir(processed_path) else [processed_path]
            
            if not csv_files or not os.path.exists(csv_files[0]):
                return None
                
            df_hist = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
            return df_hist
            
        hist_df = load_historical_data()
        
        if hist_df is None:
            st.warning("Historical data not found. Please ensure PySpark preprocessing has been run.")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                # A: Demand by Location Type
                loc_df = hist_df.groupby('Location_Type')['Daily_Total_Withdrawal'].mean().reset_index()
                fig_loc = px.bar(loc_df, x='Location_Type', y='Daily_Total_Withdrawal', 
                               title="Average Daily Demand by Location", color='Location_Type')
                st.plotly_chart(fig_loc, use_container_width=True)
                
                # C: Salary Cycle Analysis
                hist_df['Is_Salary_Day'] = hist_df['Salary_Day_Flag'].apply(lambda x: "Yes (1st-5th)" if x == 1 else "No")
                sal_df = hist_df.groupby('Is_Salary_Day')['Daily_Total_Withdrawal'].mean().reset_index()
                fig_sal = px.bar(sal_df, x='Is_Salary_Day', y='Daily_Total_Withdrawal',
                               title="Impact of Salary Days on Withdrawals", color='Is_Salary_Day',
                               color_discrete_sequence=['#ff7f0e', '#1f77b4'])
                st.plotly_chart(fig_sal, use_container_width=True)
                
                # E: ATM Usage Ranking (Top 10)
                rank_df = hist_df.groupby('ATM_ID')['Daily_Total_Withdrawal'].sum().reset_index()
                top_atms = rank_df.sort_values(by='Daily_Total_Withdrawal', ascending=False).head(10)
                fig_rank = px.bar(top_atms, x='ATM_ID', y='Daily_Total_Withdrawal', 
                                title="Top 10 Most Used ATMs (Total Volume)")
                st.plotly_chart(fig_rank, use_container_width=True)
                
            with col2:
                # B: Weekend vs Weekday
                hist_df['Day_Type'] = hist_df['Weekend_Flag'].apply(lambda x: "Weekend" if x == 1 else "Weekday")
                wknd_df = hist_df.groupby('Day_Type')['Daily_Total_Withdrawal'].mean().reset_index()
                fig_wknd = px.pie(wknd_df, names='Day_Type', values='Daily_Total_Withdrawal',
                                title="Average Demand: Weekday vs Weekend", hole=0.4)
                st.plotly_chart(fig_wknd, use_container_width=True)
                
                # G: Demand Variability (Standard Deviation)
                std_df = hist_df.groupby('ATM_ID')['Daily_Total_Withdrawal'].std().reset_index().fillna(0)
                std_df.rename(columns={'Daily_Total_Withdrawal': 'Demand_Volatility'}, inplace=True)
                top_volatility = std_df.sort_values(by='Demand_Volatility', ascending=False).head(10)
                fig_vol = px.bar(top_volatility, x='ATM_ID', y='Demand_Volatility',
                               title="Top 10 Most Unpredictable ATMs (Highest Standard Deviation)",
                               color_discrete_sequence=['#d62728'])
                st.plotly_chart(fig_vol, use_container_width=True)
                
            st.markdown("---")
            st.subheader("Hourly Demand Pattern (Simulated Profile)")
            st.markdown("*(Note: To prevent crashing the browser loading 20 Million raw rows, this represents the standard hourly multiplier curve utilized by the data engine.)*")
            # Mocking the hourly curve based on standard distribution for UI demonstration speed
            hours = list(range(24))
            volume = [1, 0.5, 0.2, 0.1, 0.2, 1, 3, 7, 10, 11, 12, 13, 15, 14, 13, 14, 16, 18, 19, 15, 10, 6, 4, 2]
            hour_df = pd.DataFrame({'Hour': hours, 'Relative_Volume': volume})
            fig_hour = px.line(hour_df, x='Hour', y='Relative_Volume', title="Standard 24-Hour ATM Activity Curve", markers=True)
            fig_hour.update_xaxes(tickmode='linear', tick0=0, dtick=2)
            st.plotly_chart(fig_hour, use_container_width=True)
