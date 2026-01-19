import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import json
import os

# Set style for better visualization
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# STEP 1: LOAD AND COMBINE DATASETS WITH PROPER HANDLING
# ============================================

def load_and_combine_datasets():
    """Load all CSV files and combine them with proper duplicate handling"""
    files = ['31.csv', '32.csv', '33.csv', '34.csv']
    dataframes = []
    
    for file in files:
        try:
            df = pd.read_csv(file)
            # Check required columns
            required_cols = ['date', 'state', 'district', 'pincode', 'bio_age_5_17', 'bio_age_17_']
            if not all(col in df.columns for col in required_cols):
                print(f"Warning: {file} doesn't have all required columns")
                continue
            dataframes.append(df)
            print(f"✓ Loaded {file}: {len(df)} rows, {df.columns.tolist()}")
        except FileNotFoundError:
            print(f"⚠ Warning: {file} not found. Skipping...")
            continue
        except Exception as e:
            print(f"⚠ Error loading {file}: {e}")
            continue
    
    if not dataframes:
        raise FileNotFoundError("No CSV files found or all files are invalid!")
    
    # Combine all dataframes
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    # Convert date column to datetime with dayfirst
    combined_df['date'] = pd.to_datetime(combined_df['date'], dayfirst=True, errors='coerce')
    
    # Sort by date
    combined_df = combined_df.sort_values('date').reset_index(drop=True)
    
    print(f"\n✅ Combined Data Summary:")
    print(f"   Total rows: {len(combined_df):,}")
    print(f"   Date range: {combined_df['date'].min().strftime('%Y-%m-%d')} to {combined_df['date'].max().strftime('%Y-%m-%d')}")
    print(f"   Unique districts: {combined_df['district'].nunique()}")
    print(f"   Unique pincodes: {combined_df['pincode'].nunique()}")
    
    return combined_df

# ============================================
# STEP 2: DATA PREPROCESSING WITH DUPLICATE HANDLING
# ============================================

def preprocess_data(df):
    """Clean and preprocess the data with proper duplicate handling"""
    print("\n🔧 Starting data preprocessing...")
    
    # Create a copy to avoid warnings
    df_clean = df.copy()
    
    # Convert to numeric where possible
    numeric_cols = ['bio_age_5_17', 'bio_age_17_']
    for col in numeric_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    # Handle duplicates: If same pincode appears twice on same date, take mean
    duplicate_cols = ['date', 'pincode']
    duplicates = df_clean.duplicated(subset=duplicate_cols, keep=False)
    
    if duplicates.any():
        print(f"   Found {duplicates.sum()} duplicate entries (same pincode on same date)")
        
        # Group by pincode and date, take mean of numeric columns
        agg_dict = {
            'bio_age_5_17': 'mean',
            'bio_age_17_': 'mean',
            'state': 'first',
            'district': 'first'
        }
        
        # Store original indices
        original_indices = df_clean.index.tolist()
        
        # Perform aggregation
        df_clean = df_clean.groupby(['date', 'pincode'], as_index=False).agg(agg_dict)
        
        print(f"   After deduplication: {len(df_clean)} rows")
    
    # Calculate total biometric updates
    df_clean['total_updates'] = df_clean['bio_age_5_17'] + df_clean['bio_age_17_']
    
    # Calculate child to adult ratio with safe division
    df_clean['child_adult_ratio'] = np.where(
        df_clean['bio_age_17_'] > 0,
        df_clean['bio_age_5_17'] / df_clean['bio_age_17_'],
        np.where(df_clean['bio_age_5_17'] > 0, 999, 0)  # Mark high ratio when no adult updates
    )
    
    # Extract time components for time series analysis
    df_clean['year'] = df_clean['date'].dt.year
    df_clean['month'] = df_clean['date'].dt.month
    df_clean['day'] = df_clean['date'].dt.day
    df_clean['day_of_week'] = df_clean['date'].dt.dayofweek
    df_clean['year_month'] = df_clean['date'].dt.strftime('%Y-%m')
    df_clean['quarter'] = df_clean['date'].dt.quarter
    
    # Handle missing values
    initial_count = len(df_clean)
    df_clean = df_clean.dropna(subset=['pincode', 'total_updates', 'date'])
    removed_count = initial_count - len(df_clean)
    
    # Reset index
    df_clean = df_clean.reset_index(drop=True)
    
    print(f"✅ Preprocessing complete:")
    print(f"   Final records: {len(df_clean):,}")
    print(f"   Removed rows (missing data): {removed_count}")
    print(f"   Total updates range: {df_clean['total_updates'].min():.0f} to {df_clean['total_updates'].max():.0f}")
    
    return df_clean

# ============================================
# STEP 3: EXTRACT AND PROCESS THANE DISTRICT DATA
# ============================================

def extract_thane_data(df):
    """Extract and process Thane district data with comprehensive analysis"""
    print("\n📍 Extracting Thane district data...")
    
    # Case-insensitive search for Thane district
    thane_mask = df['district'].str.contains('thane', case=False, na=False)
    thane_data = df[thane_mask].copy()
    
    if thane_data.empty:
        print("⚠ No data found for Thane district!")
        # Try to find any district with 'thane' in name
        all_districts = df['district'].unique()
        thane_like = [d for d in all_districts if d and isinstance(d, str) and 'thane' in d.lower()]
        print(f"   Districts that might be Thane: {thane_like}")
        return None
    
    # Basic statistics
    unique_pincodes = thane_data['pincode'].nunique()
    date_range = (thane_data['date'].min(), thane_data['date'].max())
    total_updates = thane_data['total_updates'].sum()
    
    print(f"✅ Thane District Statistics:")
    print(f"   Records: {len(thane_data):,}")
    print(f"   Unique pincodes: {unique_pincodes}")
    print(f"   Date range: {date_range[0].strftime('%Y-%m-%d')} to {date_range[1].strftime('%Y-%m-%d')}")
    print(f"   Total updates: {total_updates:,}")
    print(f"   Average daily updates: {thane_data['total_updates'].mean():.1f}")
    
    # Calculate pincode-level statistics
    pincode_stats = thane_data.groupby('pincode').agg({
        'total_updates': ['sum', 'mean', 'std', 'count'],
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum',
        'date': ['min', 'max', 'nunique']
    }).round(2)
    
    # Flatten column names
    pincode_stats.columns = [
        'total_sum', 'total_mean', 'total_std', 'record_count',
        'child_sum', 'adult_sum',
        'first_date', 'last_date', 'unique_days'
    ]
    
    pincode_stats = pincode_stats.reset_index()
    
    # Calculate additional metrics
    pincode_stats['child_ratio'] = pincode_stats['child_sum'] / (pincode_stats['total_sum'] + 0.01)
    pincode_stats['adult_ratio'] = pincode_stats['adult_sum'] / (pincode_stats['total_sum'] + 0.01)
    pincode_stats['update_frequency'] = pincode_stats['record_count'] / pincode_stats['unique_days']
    
    # Calculate days between first and last record
    pincode_stats['date_range_days'] = (pd.to_datetime(pincode_stats['last_date']) - 
                                        pd.to_datetime(pincode_stats['first_date'])).dt.days
    
    print(f"\n📊 Top 10 Pincodes in Thane by Total Updates:")
    top_pincodes = pincode_stats.sort_values('total_sum', ascending=False).head(10)
    for idx, row in top_pincodes.iterrows():
        print(f"   Pincode {row['pincode']}: {row['total_sum']:.0f} updates "
              f"(Child: {row['child_ratio']:.1%}, Adult: {row['adult_ratio']:.1%})")
    
    return thane_data, pincode_stats

# ============================================
# STEP 4: COMPREHENSIVE TIME SERIES ANALYSIS FOR THANE
# ============================================

def perform_time_series_analysis(thane_data):
    """Perform comprehensive time series analysis for Thane district"""
    print("\n📈 Performing time series analysis for Thane...")
    
    if thane_data is None or thane_data.empty:
        print("⚠ No Thane data available for time series analysis")
        return None, None
    
    # Create time series at different granularities
    time_series_data = {}
    
    # 1. Daily time series
    daily_ts = thane_data.groupby('date').agg({
        'total_updates': 'sum',
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    
    # Fill missing dates
    date_range = pd.date_range(start=daily_ts['date'].min(), end=daily_ts['date'].max(), freq='D')
    daily_ts = daily_ts.set_index('date').reindex(date_range).fillna(0).reset_index()
    daily_ts = daily_ts.rename(columns={'index': 'date'})
    
    # 2. Weekly aggregation
    weekly_ts = daily_ts.copy()
    weekly_ts['week'] = weekly_ts['date'].dt.to_period('W').dt.start_time
    weekly_ts = weekly_ts.groupby('week').agg({
        'total_updates': 'sum',
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index().rename(columns={'week': 'date'})
    
    # 3. Monthly aggregation
    monthly_ts = daily_ts.copy()
    monthly_ts['month'] = monthly_ts['date'].dt.to_period('M').dt.start_time
    monthly_ts = monthly_ts.groupby('month').agg({
        'total_updates': 'sum',
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index().rename(columns={'month': 'date'})
    
    # 4. Calculate moving averages
    for window in [7, 14, 30]:  # 7-day, 14-day, 30-day moving averages
        daily_ts[f'total_ma_{window}'] = daily_ts['total_updates'].rolling(window=window, min_periods=1).mean()
        daily_ts[f'child_ma_{window}'] = daily_ts['bio_age_5_17'].rolling(window=window, min_periods=1).mean()
        daily_ts[f'adult_ma_{window}'] = daily_ts['bio_age_17_'].rolling(window=window, min_periods=1).mean()
    
    # 5. Calculate growth rates
    daily_ts['total_growth'] = daily_ts['total_updates'].pct_change(fill_method=None) * 100
    weekly_ts['total_growth'] = weekly_ts['total_updates'].pct_change(fill_method=None) * 100
    monthly_ts['total_growth'] = monthly_ts['total_updates'].pct_change(fill_method=None) * 100
    
    # 6. Detect anomalies (simple z-score method)
    daily_ts['total_zscore'] = (daily_ts['total_updates'] - daily_ts['total_updates'].mean()) / daily_ts['total_updates'].std()
    daily_ts['is_anomaly'] = abs(daily_ts['total_zscore']) > 2  # 2 standard deviations
    
    # 7. Perform stationarity test
    try:
        adf_result = adfuller(daily_ts['total_updates'].dropna())
        stationarity = "Stationary" if adf_result[1] < 0.05 else "Non-Stationary"
        print(f"   Time Series Stationarity Test: {stationarity} (p-value: {adf_result[1]:.4f})")
    except:
        print("   Stationarity test could not be performed")
    
    time_series_data = {
        'daily': daily_ts,
        'weekly': weekly_ts,
        'monthly': monthly_ts
    }
    
    # Individual pincode time series
    pincode_time_series = {}
    top_pincodes = thane_data.groupby('pincode')['total_updates'].sum().nlargest(10).index.tolist()
    
    for pincode in top_pincodes:
        pincode_daily = thane_data[thane_data['pincode'] == pincode].groupby('date').agg({
            'total_updates': 'sum',
            'bio_age_5_17': 'sum',
            'bio_age_17_': 'sum'
        }).reset_index()
        
        # Fill missing dates
        pincode_date_range = pd.date_range(start=pincode_daily['date'].min(), 
                                          end=pincode_daily['date'].max(), 
                                          freq='D')
        pincode_daily = pincode_daily.set_index('date').reindex(pincode_date_range).fillna(0).reset_index()
        pincode_daily = pincode_daily.rename(columns={'index': 'date'})
        
        pincode_time_series[pincode] = pincode_daily
    
    print(f"✅ Time series analysis complete:")
    print(f"   Daily records: {len(daily_ts)}")
    print(f"   Weekly records: {len(weekly_ts)}")
    print(f"   Monthly records: {len(monthly_ts)}")
    print(f"   Top pincodes analyzed: {len(pincode_time_series)}")
    
    return time_series_data, pincode_time_series

# ============================================
# STEP 5: RISK ANALYSIS AND CLUSTERING FOR THANE
# ============================================

def perform_risk_analysis(thane_data, pincode_stats):
    """Perform risk analysis and clustering for Thane pincodes"""
    print("\n⚠️ Performing risk analysis for Thane pincodes...")
    
    if thane_data is None or thane_data.empty:
        return None
    
    # Calculate risk scores for each pincode
    risk_data = pincode_stats.copy()
    
    # Normalize metrics for scoring
    scaler = StandardScaler()
    metrics_to_scale = ['total_sum', 'total_mean', 'total_std', 'child_ratio', 'update_frequency']
    
    for metric in metrics_to_scale:
        if metric in risk_data.columns:
            risk_data[f'{metric}_scaled'] = scaler.fit_transform(risk_data[[metric]])
    
    # Calculate composite risk score (weighted)
    risk_data['risk_score'] = (
        risk_data.get('total_sum_scaled', 0) * 0.3 +
        risk_data.get('total_mean_scaled', 0) * 0.25 +
        risk_data.get('total_std_scaled', 0) * 0.2 +
        risk_data.get('child_ratio_scaled', 0) * 0.15 +
        risk_data.get('update_frequency_scaled', 0) * 0.1
    )
    
    # Categorize risk levels
    risk_quartiles = risk_data['risk_score'].quantile([0.25, 0.5, 0.75])
    
    def categorize_risk(score):
        if score >= risk_quartiles[0.75]:
            return 'Critical'
        elif score >= risk_quartiles[0.5]:
            return 'High'
        elif score >= risk_quartiles[0.25]:
            return 'Medium'
        else:
            return 'Low'
    
    risk_data['risk_level'] = risk_data['risk_score'].apply(categorize_risk)
    
    # Categorize problem type
    def categorize_problem(row):
        if row['child_ratio'] > 0.7:
            return 'Child-Heavy Failure'
        elif row['adult_ratio'] > 0.7:
            return 'Adult-Heavy Failure'
        elif row['total_mean'] > risk_data['total_mean'].quantile(0.75):
            return 'All-Age Failure'
        else:
            return 'Stable/Normal'
    
    risk_data['problem_type'] = risk_data.apply(categorize_problem, axis=1)
    
    # Perform K-means clustering
    try:
        clustering_features = ['total_sum_scaled', 'total_mean_scaled', 'child_ratio_scaled']
        valid_features = [f for f in clustering_features if f in risk_data.columns]
        
        if len(valid_features) >= 2:
            X = risk_data[valid_features].fillna(0)
            
            # Determine optimal k using elbow method
            wcss = []
            max_clusters = min(10, len(X))
            
            for k in range(1, max_clusters + 1):
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(X)
                wcss.append(kmeans.inertia_)
            
            # Use silhouette score to find optimal k
            from sklearn.metrics import silhouette_score
            
            best_k = 3  # Default
            best_score = -1
            
            for k in range(2, min(6, max_clusters)):
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                if len(set(labels)) > 1:
                    score = silhouette_score(X, labels)
                    if score > best_score:
                        best_score = score
                        best_k = k
            
            # Apply clustering with optimal k
            kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
            risk_data['cluster'] = kmeans.fit_predict(X)
            
            # Name clusters based on characteristics
            cluster_stats = risk_data.groupby('cluster').agg({
                'total_mean': 'mean',
                'child_ratio': 'mean',
                'update_frequency': 'mean'
            })
            
            cluster_names = {}
            for cluster_id in range(best_k):
                stats = cluster_stats.loc[cluster_id]
                if stats['total_mean'] > risk_data['total_mean'].quantile(0.75):
                    if stats['child_ratio'] > 0.5:
                        cluster_names[cluster_id] = 'High Child Failure'
                    else:
                        cluster_names[cluster_id] = 'High Adult Failure'
                else:
                    cluster_names[cluster_id] = f'Cluster {cluster_id + 1}'
            
            risk_data['cluster_name'] = risk_data['cluster'].map(cluster_names)
            
            print(f"✅ Clustering complete: {best_k} clusters identified")
        else:
            risk_data['cluster'] = 0
            risk_data['cluster_name'] = 'Single Cluster'
    except Exception as e:
        print(f"⚠ Clustering failed: {e}")
        risk_data['cluster'] = 0
        risk_data['cluster_name'] = 'Not Clustered'
    
    print(f"✅ Risk analysis complete:")
    print(f"   Critical risk pincodes: {(risk_data['risk_level'] == 'Critical').sum()}")
    print(f"   High risk pincodes: {(risk_data['risk_level'] == 'High').sum()}")
    print(f"   Problem types: {risk_data['problem_type'].value_counts().to_dict()}")
    
    return risk_data

# ============================================
# STEP 6: CREATE COMPREHENSIVE THANE DASHBOARD
# ============================================

def create_thane_dashboard(thane_data, pincode_stats, time_series_data, pincode_time_series, risk_data):
    """Create comprehensive dashboard for Thane district analysis"""
    print("\n📊 Creating comprehensive Thane district dashboard...")
    
    if thane_data is None or thane_data.empty:
        print("⚠ No Thane data available for dashboard creation")
        return None
    
    # Create a comprehensive dashboard with multiple subplots
    fig = make_subplots(
        rows=5, cols=4,
        subplot_titles=(
            '1. Thane: Daily Update Trend',
            '2. Thane: Weekly Trend',
            '3. Thane: Monthly Trend',
            '4. Risk Level Distribution',
            '5. Top 10 Pincodes by Total Updates',
            '6. Child vs Adult Updates Pattern',
            '7. Update Frequency Distribution',
            '8. Problem Type Analysis',
            '9. Moving Averages (7-day, 14-day, 30-day)',
            '10. Growth Rate Analysis',
            '11. Pincode Clusters (K-means)',
            '12. Daily Pattern (Day of Week)',
            '13. Top Pincode: Time Series 1',
            '14. Top Pincode: Time Series 2',
            '15. Top Pincode: Time Series 3',
            '16. Anomaly Detection',
            '17. Cumulative Updates Over Time',
            '18. Heatmap: Updates by Day of Week',
            '19. Box Plot: Updates by Risk Level',
            '20. Failure Pattern Correlation'
        ),
        specs=[
            [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}, {'type': 'pie'}],
            [{'type': 'bar'}, {'type': 'scatter'}, {'type': 'histogram'}, {'type': 'bar'}],
            [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}],
            [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}],
            [{'type': 'scatter'}, {'type': 'heatmap'}, {'type': 'box'}, {'type': 'heatmap'}]
        ],
        vertical_spacing=0.06,
        horizontal_spacing=0.08
    )
    
    # 1. Daily Update Trend
    if time_series_data and 'daily' in time_series_data:
        daily_ts = time_series_data['daily']
        fig.add_trace(
            go.Scatter(
                x=daily_ts['date'], 
                y=daily_ts['total_updates'],
                mode='lines',
                name='Daily Updates',
                line=dict(width=2, color='blue'),
                fill='tozeroy',
                fillcolor='rgba(0, 0, 255, 0.1)'
            ),
            row=1, col=1
        )
    
    # 2. Weekly Trend
    if time_series_data and 'weekly' in time_series_data:
        weekly_ts = time_series_data['weekly']
        fig.add_trace(
            go.Scatter(
                x=weekly_ts['date'], 
                y=weekly_ts['total_updates'],
                mode='lines+markers',
                name='Weekly',
                line=dict(width=3, color='green'),
                marker=dict(size=8)
            ),
            row=1, col=2
        )
    
    # 3. Monthly Trend
    if time_series_data and 'monthly' in time_series_data:
        monthly_ts = time_series_data['monthly']
        fig.add_trace(
            go.Bar(
                x=monthly_ts['date'], 
                y=monthly_ts['total_updates'],
                name='Monthly',
                marker_color='orange'
            ),
            row=1, col=3
        )
    
    # 4. Risk Level Distribution
    if risk_data is not None:
        risk_counts = risk_data['risk_level'].value_counts()
        fig.add_trace(
            go.Pie(
                labels=risk_counts.index,
                values=risk_counts.values,
                hole=0.4,
                marker_colors=['#FF6B6B', '#FFA726', '#42A5F5', '#66BB6A'],
                textinfo='label+percent'
            ),
            row=1, col=4
        )
    
    # 5. Top 10 Pincodes by Total Updates
    if pincode_stats is not None:
        top_pincodes = pincode_stats.sort_values('total_sum', ascending=False).head(10)
        fig.add_trace(
            go.Bar(
                x=top_pincodes['pincode'].astype(str),
                y=top_pincodes['total_sum'],
                name='Top Pincodes',
                marker_color='purple',
                text=top_pincodes['total_sum'].round(0),
                textposition='auto'
            ),
            row=2, col=1
        )
    
    # 6. Child vs Adult Updates Pattern
    if pincode_stats is not None:
        fig.add_trace(
            go.Scatter(
                x=pincode_stats['child_sum'],
                y=pincode_stats['adult_sum'],
                mode='markers',
                marker=dict(
                    size=pincode_stats['total_sum'] / pincode_stats['total_sum'].max() * 30 + 5,
                    color=pincode_stats['total_sum'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Total Updates")
                ),
                text=pincode_stats['pincode'].astype(str),
                hoverinfo='text+x+y'
            ),
            row=2, col=2
        )
    
    # 7. Update Frequency Distribution
    if pincode_stats is not None and 'update_frequency' in pincode_stats.columns:
        fig.add_trace(
            go.Histogram(
                x=pincode_stats['update_frequency'],
                nbinsx=30,
                name='Frequency Dist',
                marker_color='teal'
            ),
            row=2, col=3
        )
    
    # 8. Problem Type Analysis
    if risk_data is not None:
        problem_counts = risk_data['problem_type'].value_counts()
        fig.add_trace(
            go.Bar(
                x=problem_counts.index,
                y=problem_counts.values,
                name='Problem Types',
                marker_color=['#FF5252', '#448AFF', '#69F0AE', '#FFD740'],
                text=problem_counts.values,
                textposition='auto'
            ),
            row=2, col=4
        )
    
    # 9. Moving Averages
    if time_series_data and 'daily' in time_series_data:
        daily_ts = time_series_data['daily']
        for window, color in [(7, 'red'), (14, 'green'), (30, 'blue')]:
            col_name = f'total_ma_{window}'
            if col_name in daily_ts.columns:
                fig.add_trace(
                    go.Scatter(
                        x=daily_ts['date'],
                        y=daily_ts[col_name],
                        mode='lines',
                        name=f'{window}-day MA',
                        line=dict(width=2, color=color, dash='dash')
                    ),
                    row=3, col=1
                )
    
    # 10. Growth Rate Analysis
    if time_series_data and 'daily' in time_series_data:
        daily_ts = time_series_data['daily']
        if 'total_growth' in daily_ts.columns:
            fig.add_trace(
                go.Scatter(
                    x=daily_ts['date'],
                    y=daily_ts['total_growth'],
                    mode='lines',
                    name='Growth Rate',
                    line=dict(width=2, color='orange'),
                    fill='tozeroy',
                    fillcolor='rgba(255, 165, 0, 0.2)'
                ),
                row=3, col=2
            )
    
    # 11. Pincode Clusters
    if risk_data is not None and 'cluster' in risk_data.columns:
        if 'total_mean' in risk_data.columns and 'child_ratio' in risk_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=risk_data['total_mean'],
                    y=risk_data['child_ratio'],
                    mode='markers',
                    marker=dict(
                        size=15,
                        color=risk_data['cluster'],
                        colorscale='Rainbow',
                        showscale=True,
                        colorbar=dict(title="Cluster")
                    ),
                    text=risk_data['pincode'].astype(str) + '<br>' + risk_data['risk_level'],
                    hoverinfo='text'
                ),
                row=3, col=3
            )
    
    # 12. Daily Pattern (Day of Week)
    if thane_data is not None and 'day_of_week' in thane_data.columns:
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        daily_pattern = thane_data.groupby('day_of_week')['total_updates'].sum().reset_index()
        daily_pattern['day_name'] = daily_pattern['day_of_week'].apply(lambda x: day_names[x] if x < 7 else 'Unknown')
        
        fig.add_trace(
            go.Bar(
                x=daily_pattern['day_name'],
                y=daily_pattern['total_updates'],
                name='Day of Week',
                marker_color='lightblue'
            ),
            row=3, col=4
        )
    
    # 13-15. Top Pincode Time Series
    if pincode_time_series and len(pincode_time_series) >= 3:
        top_pincodes = list(pincode_time_series.keys())[:3]
        col_positions = [(4, 1), (4, 2), (4, 3)]
        
        for idx, pincode in enumerate(top_pincodes):
            row, col = col_positions[idx]
            ts_data = pincode_time_series[pincode]
            
            fig.add_trace(
                go.Scatter(
                    x=ts_data['date'],
                    y=ts_data['total_updates'],
                    mode='lines',
                    name=f'Pincode {pincode}',
                    line=dict(width=2)
                ),
                row=row, col=col
            )
    
    # 16. Anomaly Detection
    if time_series_data and 'daily' in time_series_data:
        daily_ts = time_series_data['daily']
        if 'is_anomaly' in daily_ts.columns:
            anomalies = daily_ts[daily_ts['is_anomaly']]
            
            fig.add_trace(
                go.Scatter(
                    x=anomalies['date'],
                    y=anomalies['total_updates'],
                    mode='markers',
                    name='Anomalies',
                    marker=dict(
                        size=10,
                        color='red',
                        symbol='x'
                    )
                ),
                row=4, col=4
            )
    
    # 17. Cumulative Updates Over Time
    if time_series_data and 'daily' in time_series_data:
        daily_ts = time_series_data['daily']
        daily_ts['cumulative'] = daily_ts['total_updates'].cumsum()
        
        fig.add_trace(
            go.Scatter(
                x=daily_ts['date'],
                y=daily_ts['cumulative'],
                mode='lines',
                name='Cumulative',
                line=dict(width=3, color='darkblue')
            ),
            row=5, col=1
        )
    
    # 18. Heatmap: Updates by Day of Week
    if thane_data is not None and 'day_of_week' in thane_data.columns and 'month' in thane_data.columns:
        heatmap_data = thane_data.pivot_table(
            values='total_updates',
            index='day_of_week',
            columns='month',
            aggfunc='sum',
            fill_value=0
        )
        
        fig.add_trace(
            go.Heatmap(
                z=heatmap_data.values,
                x=[f'Month {int(col)}' for col in heatmap_data.columns],
                y=[day_names[int(idx)] if idx < 7 else 'Unknown' for idx in heatmap_data.index],
                colorscale='YlOrRd',
                showscale=True
            ),
            row=5, col=2
        )
    
    # 19. Box Plot: Updates by Risk Level
    if risk_data is not None and 'risk_level' in risk_data.columns:
        box_data = []
        risk_levels = ['Low', 'Medium', 'High', 'Critical']
        
        for level in risk_levels:
            level_data = risk_data[risk_data['risk_level'] == level]['total_mean']
            if len(level_data) > 0:
                box_data.append(go.Box(
                    y=level_data,
                    name=level,
                    boxpoints='all',
                    jitter=0.3,
                    pointpos=-1.8
                ))
        
        for trace in box_data:
            fig.add_trace(trace, row=5, col=3)
    
    # 20. Failure Pattern Correlation
    if pincode_stats is not None:
        corr_cols = ['total_sum', 'total_mean', 'child_ratio', 'adult_ratio', 'update_frequency']
        available_cols = [col for col in corr_cols if col in pincode_stats.columns]
        
        if len(available_cols) >= 2:
            corr_matrix = pincode_stats[available_cols].corr()
            
            fig.add_trace(
                go.Heatmap(
                    z=corr_matrix.values,
                    x=available_cols,
                    y=available_cols,
                    colorscale='RdBu',
                    zmid=0,
                    text=corr_matrix.round(2).values,
                    texttemplate='%{text}',
                    textfont={"size": 10}
                ),
                row=5, col=4
            )
    
    # Update layout
    fig.update_layout(
        title={
            'text': 'THANE DISTRICT: COMPREHENSIVE BIOMETRIC FAILURE ANALYSIS DASHBOARD',
            'font': {'size': 24, 'color': 'darkblue'},
            'x': 0.5,
            'xanchor': 'center'
        },
        height=2000,
        width=2000,
        showlegend=False,
        template='plotly_white',
        margin=dict(l=50, r=50, t=100, b=50)
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=1, col=2)
    fig.update_xaxes(title_text="Date", row=1, col=3)
    fig.update_xaxes(title_text="Pincode", row=2, col=1)
    fig.update_xaxes(title_text="Child Updates", row=2, col=2)
    fig.update_xaxes(title_text="Update Frequency", row=2, col=3)
    fig.update_xaxes(title_text="Problem Type", row=2, col=4)
    
    fig.update_yaxes(title_text="Total Updates", row=1, col=1)
    fig.update_yaxes(title_text="Total Updates", row=1, col=2)
    fig.update_yaxes(title_text="Total Updates", row=1, col=3)
    fig.update_yaxes(title_text="Total Updates", row=2, col=1)
    fig.update_yaxes(title_text="Adult Updates", row=2, col=2)
    fig.update_yaxes(title_text="Frequency", row=2, col=3)
    fig.update_yaxes(title_text="Count", row=2, col=4)
    
    # Save dashboard
    fig.write_html("thane_comprehensive_dashboard.html")
    print("✅ Thane dashboard saved as 'thane_comprehensive_dashboard.html'")
    
    return fig

# ============================================
# STEP 7: PREDICT FUTURE PROBLEM AREAS FOR THANE
# ============================================

def predict_future_problems_thane(time_series_data, pincode_time_series, risk_data):
    """Predict future problem areas for Thane district"""
    print("\n🔮 Predicting future problem areas for Thane...")
    
    predictions = []
    
    if time_series_data and 'daily' in time_series_data:
        daily_ts = time_series_data['daily']
        
        # Simple trend prediction using linear regression
        from sklearn.linear_model import LinearRegression
        
        # Prepare data for prediction
        X = np.arange(len(daily_ts)).reshape(-1, 1)
        y = daily_ts['total_updates'].values
        
        # Fit model
        model = LinearRegression()
        model.fit(X, y)
        
        # Predict next 7 days
        future_days = 7
        X_future = np.arange(len(daily_ts), len(daily_ts) + future_days).reshape(-1, 1)
        y_future = model.predict(X_future)
        
        # Calculate trend
        current_avg = daily_ts['total_updates'].tail(7).mean()
        future_avg = y_future.mean()
        trend = 'Increasing' if future_avg > current_avg * 1.1 else 'Decreasing' if future_avg < current_avg * 0.9 else 'Stable'
        
        predictions.append({
            'type': 'District_Trend',
            'trend': trend,
            'current_avg': current_avg,
            'predicted_avg': future_avg,
            'change_percent': ((future_avg - current_avg) / current_avg * 100) if current_avg > 0 else 0
        })
    
    # Predict for individual pincodes
    if pincode_time_series and risk_data is not None:
        high_risk_pincodes = risk_data[risk_data['risk_level'].isin(['High', 'Critical'])]['pincode'].tolist()
        
        for pincode in high_risk_pincodes[:5]:  # Limit to top 5 high risk pincodes
            if pincode in pincode_time_series:
                ts_data = pincode_time_series[pincode]
                
                if len(ts_data) >= 10:  # Need enough data for prediction
                    # Calculate growth rate
                    recent = ts_data['total_updates'].tail(7).mean()
                    previous = ts_data['total_updates'].head(7).mean() if len(ts_data) >= 14 else recent
                    
                    growth_rate = ((recent - previous) / previous * 100) if previous > 0 else 0
                    
                    risk_level = risk_data[risk_data['pincode'] == pincode]['risk_level'].iloc[0] if len(risk_data[risk_data['pincode'] == pincode]) > 0 else 'Unknown'
                    problem_type = risk_data[risk_data['pincode'] == pincode]['problem_type'].iloc[0] if len(risk_data[risk_data['pincode'] == pincode]) > 0 else 'Unknown'
                    
                    predictions.append({
                        'pincode': pincode,
                        'risk_level': risk_level,
                        'problem_type': problem_type,
                        'current_avg': recent,
                        'growth_rate': growth_rate,
                        'trend': 'Rising' if growth_rate > 20 else 'Stable' if abs(growth_rate) <= 20 else 'Declining',
                        'action_required': 'Yes' if growth_rate > 20 or risk_level in ['High', 'Critical'] else 'Monitor'
                    })
    
    predictions_df = pd.DataFrame(predictions)
    
    print(f"✅ Future predictions generated: {len(predictions)} forecasts")
    if not predictions_df.empty:
        print("\n📋 Prediction Summary:")
        for idx, pred in predictions_df.iterrows():
            if 'pincode' in pred:
                print(f"   Pincode {pred['pincode']}: {pred['trend']} trend ({pred['growth_rate']:.1f}% growth)")
            else:
                print(f"   District Trend: {pred['trend']} ({pred['change_percent']:.1f}% change)")
    
    return predictions_df

# ============================================
# STEP 8: GENERATE RECOMMENDATIONS FOR THANE
# ============================================

def generate_thane_recommendations(risk_data, predictions_df):
    """Generate targeted recommendations for Thane district"""
    print("\n💡 Generating recommendations for Thane...")
    
    recommendations = []
    
    if risk_data is not None:
        # Critical risk pincodes
        critical_pincodes = risk_data[risk_data['risk_level'] == 'Critical']
        
        for _, row in critical_pincodes.iterrows():
            if row['problem_type'] == 'Child-Heavy Failure':
                rec = {
                    'pincode': row['pincode'],
                    'priority': 'CRITICAL',
                    'issue': 'High child biometric failure rate',
                    'recommendation': [
                        'Deploy pediatric-friendly biometric devices',
                        'Train operators on child biometric capture techniques',
                        'Implement age-specific matching thresholds',
                        'Schedule regular equipment calibration'
                    ],
                    'expected_impact': 'Reduce child failures by 60-80%',
                    'timeline': 'Immediate (1-2 weeks)',
                    'cost_estimate': 'Medium'
                }
            elif row['problem_type'] == 'Adult-Heavy Failure':
                rec = {
                    'pincode': row['pincode'],
                    'priority': 'HIGH',
                    'issue': 'High adult biometric failure rate',
                    'recommendation': [
                        'Implement multi-modal authentication (face + fingerprint)',
                        'Relax fingerprint matching thresholds for manual workers',
                        'Provide hand care facilities at centers',
                        'Deploy higher quality fingerprint scanners'
                    ],
                    'expected_impact': 'Reduce adult failures by 40-60%',
                    'timeline': 'Short-term (2-4 weeks)',
                    'cost_estimate': 'Medium-High'
                }
            elif row['problem_type'] == 'All-Age Failure':
                rec = {
                    'pincode': row['pincode'],
                    'priority': 'URGENT',
                    'issue': 'Systemic biometric capture issues',
                    'recommendation': [
                        'Complete equipment audit and replacement',
                        'Staff retraining on all devices',
                        'Environmental assessment (lighting, temperature)',
                        'Implement backup authentication methods'
                    ],
                    'expected_impact': 'Reduce overall failures by 70-90%',
                    'timeline': 'Immediate (1 week)',
                    'cost_estimate': 'High'
                }
            else:
                rec = {
                    'pincode': row['pincode'],
                    'priority': 'MEDIUM',
                    'issue': 'General biometric issues',
                    'recommendation': [
                        'Schedule preventive maintenance',
                        'Increase quality checks',
                        'Monitor daily performance metrics'
                    ],
                    'expected_impact': 'Improve reliability by 30-50%',
                    'timeline': 'Ongoing',
                    'cost_estimate': 'Low'
                }
            
            recommendations.append(rec)
    
    # Add predictions-based recommendations
    if predictions_df is not None and not predictions_df.empty:
        for _, pred in predictions_df.iterrows():
            if 'pincode' in pred and pred['trend'] == 'Rising' and pred['growth_rate'] > 20:
                rec = {
                    'pincode': pred['pincode'],
                    'priority': 'PREVENTIVE',
                    'issue': f"Rising failure trend ({pred['growth_rate']:.1f}% growth)",
                    'recommendation': [
                        'Schedule preventive maintenance before peak',
                        'Increase spare equipment inventory',
                        'Prepare temporary enrollment camps',
                        'Pre-allocate additional staff'
                    ],
                    'expected_impact': 'Prevent service disruption',
                    'timeline': 'Proactive (before issues occur)',
                    'cost_estimate': 'Low-Medium'
                }
                recommendations.append(rec)
    
    recommendations_df = pd.DataFrame(recommendations)
    
    print(f"✅ Generated {len(recommendations)} recommendations")
    
    return recommendations_df

# ============================================
# STEP 9: EXPORT COMPREHENSIVE ANALYSIS REPORT
# ============================================

def export_thane_analysis_report(thane_data, pincode_stats, time_series_data, 
                               risk_data, predictions_df, recommendations_df):
    """Export comprehensive analysis report for Thane district"""
    print("\n📄 Exporting comprehensive analysis report...")
    
    with open('thane_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("THANE DISTRICT: AADHAAR BIOMETRIC UPDATE FAILURE ANALYSIS REPORT\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("📅 REPORT GENERATED: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + "\n")
        f.write("-" * 100 + "\n\n")
        
        # Executive Summary
        f.write("📊 EXECUTIVE SUMMARY\n")
        f.write("-" * 40 + "\n")
        
        if thane_data is not None:
            f.write(f"• Total Records Analyzed: {len(thane_data):,}\n")
            f.write(f"• Unique Pincodes in Thane: {thane_data['pincode'].nunique()}\n")
            f.write(f"• Analysis Period: {thane_data['date'].min().strftime('%Y-%m-%d')} to {thane_data['date'].max().strftime('%Y-%m-%d')}\n")
            f.write(f"• Total Biometric Updates: {thane_data['total_updates'].sum():,}\n")
            f.write(f"• Child Updates (5-17): {thane_data['bio_age_5_17'].sum():,}\n")
            f.write(f"• Adult Updates (17+): {thane_data['bio_age_17_'].sum():,}\n")
            f.write(f"• Average Daily Updates: {thane_data['total_updates'].mean():.1f}\n\n")
        
        # Risk Analysis Summary
        if risk_data is not None:
            f.write("⚠️ RISK ANALYSIS SUMMARY\n")
            f.write("-" * 40 + "\n")
            
            risk_dist = risk_data['risk_level'].value_counts()
            for level in ['Critical', 'High', 'Medium', 'Low']:
                if level in risk_dist.index:
                    count = risk_dist[level]
                    percentage = (count / len(risk_data)) * 100
                    f.write(f"• {level} Risk: {count} pincodes ({percentage:.1f}%)\n")
            
            f.write(f"\n• Most Common Problem: {risk_data['problem_type'].mode().iloc[0] if len(risk_data) > 0 else 'N/A'}\n")
            
            if 'cluster' in risk_data.columns and risk_data['cluster'].nunique() > 1:
                f.write(f"• Identified Clusters: {risk_data['cluster'].nunique()} distinct patterns\n")
            f.write("\n")
        
        # Top Problem Pincodes
        if pincode_stats is not None:
            f.write("🔴 TOP 5 HIGH-RISK PINCODES\n")
            f.write("-" * 40 + "\n")
            
            top_risky = pincode_stats.sort_values('total_sum', ascending=False).head(5)
            for idx, row in top_risky.iterrows():
                f.write(f"{idx + 1}. Pincode {row['pincode']}:\n")
                f.write(f"   • Total Updates: {row['total_sum']:.0f}\n")
                f.write(f"   • Daily Average: {row['total_mean']:.1f}\n")
                f.write(f"   • Child Ratio: {row['child_ratio']:.1%}\n")
                f.write(f"   • Record Count: {row['record_count']}\n\n")
        
        # Time Series Insights
        if time_series_data and 'daily' in time_series_data:
            daily_ts = time_series_data['daily']
            
            f.write("📈 TIME SERIES INSIGHTS\n")
            f.write("-" * 40 + "\n")
            
            # Peak days
            peak_day = daily_ts.loc[daily_ts['total_updates'].idxmax()]
            f.write(f"• Peak Update Day: {peak_day['date'].strftime('%Y-%m-%d')} ({peak_day['total_updates']:.0f} updates)\n")
            
            # Trend analysis
            if 'total_growth' in daily_ts.columns:
                avg_growth = daily_ts['total_growth'].mean()
                f.write(f"• Average Daily Growth: {avg_growth:.2f}%\n")
            
            # Anomalies
            if 'is_anomaly' in daily_ts.columns:
                anomaly_count = daily_ts['is_anomaly'].sum()
                f.write(f"• Anomaly Days Detected: {anomaly_count}\n")
            
            f.write(f"• Total Days Analyzed: {len(daily_ts)}\n")
            f.write(f"• Date Range: {daily_ts['date'].min().strftime('%Y-%m-%d')} to {daily_ts['date'].max().strftime('%Y-%m-%d')}\n\n")
        
        # Predictions
        if predictions_df is not None and not predictions_df.empty:
            f.write("🔮 FUTURE PREDICTIONS\n")
            f.write("-" * 40 + "\n")
            
            rising_trends = predictions_df[predictions_df['trend'] == 'Rising']
            if len(rising_trends) > 0:
                f.write(f"• Pincodes with Rising Trends: {len(rising_trends)}\n")
                for _, pred in rising_trends.head(3).iterrows():
                    if 'pincode' in pred:
                        f.write(f"  - Pincode {pred['pincode']}: {pred['growth_rate']:.1f}% growth\n")
            
            district_pred = predictions_df[predictions_df['type'] == 'District_Trend']
            if not district_pred.empty:
                pred = district_pred.iloc[0]
                f.write(f"• District Trend: {pred['trend']} ({pred['change_percent']:.1f}% expected change)\n")
            f.write("\n")
        
        # Recommendations
        if recommendations_df is not None and not recommendations_df.empty:
            f.write("💡 RECOMMENDATIONS & ACTION PLAN\n")
            f.write("-" * 40 + "\n")
            
            # Group by priority
            for priority in ['CRITICAL', 'URGENT', 'HIGH', 'PREVENTIVE', 'MEDIUM']:
                priority_recs = recommendations_df[recommendations_df['priority'] == priority]
                
                if not priority_recs.empty:
                    f.write(f"\n{priority} PRIORITY ACTIONS:\n")
                    f.write("-" * 30 + "\n")
                    
                    for idx, rec in priority_recs.iterrows():
                        f.write(f"\n📍 Pincode {rec['pincode']}:\n")
                        f.write(f"   Issue: {rec['issue']}\n")
                        f.write(f"   Timeline: {rec['timeline']}\n")
                        f.write(f"   Expected Impact: {rec['expected_impact']}\n")
                        f.write(f"   Cost Estimate: {rec['cost_estimate']}\n")
                        f.write(f"   Actions:\n")
                        for action in rec['recommendation']:
                            f.write(f"     • {action}\n")
            
            f.write("\n" + "=" * 100 + "\n")
            f.write("📋 IMPLEMENTATION ROADMAP\n")
            f.write("-" * 40 + "\n")
            
            f.write("\nPhase 1: Immediate Actions (Week 1-2)\n")
            f.write("• Address Critical and Urgent priority pincodes\n")
            f.write("• Deploy emergency equipment where needed\n")
            f.write("• Initiate staff training programs\n\n")
            
            f.write("Phase 2: Short-term Improvements (Week 3-8)\n")
            f.write("• Implement High priority recommendations\n")
            f.write("• Complete equipment audits and replacements\n")
            f.write("• Establish monitoring dashboards\n\n")
            
            f.write("Phase 3: Long-term Sustainability (Month 3-6)\n")
            f.write("• Address Medium priority items\n")
            f.write("• Implement preventive maintenance schedules\n")
            f.write("• Establish continuous improvement process\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("📊 KEY PERFORMANCE INDICATORS (KPIs) TO MONITOR\n")
        f.write("-" * 40 + "\n")
        
        f.write("1. Failure Rate: Target < 5% daily failure rate\n")
        f.write("2. Resolution Time: Target < 24 hours for critical issues\n")
        f.write("3. Equipment Uptime: Target > 95% availability\n")
        f.write("4. User Satisfaction: Target > 90% success rate\n")
        f.write("5. Cost per Resolution: Target reduction by 30% in 6 months\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("✅ ANALYSIS COMPLETE - THANE DISTRICT\n")
        f.write("=" * 100 + "\n")
    
    print("✅ Analysis report exported as 'thane_analysis_report.txt'")
    
    # Also export data to CSV for further analysis
    if risk_data is not None:
        risk_data.to_csv('thane_risk_analysis.csv', index=False)
        print("✅ Risk analysis data exported as 'thane_risk_analysis.csv'")
    
    if recommendations_df is not None and not recommendations_df.empty:
        recommendations_df.to_csv('thane_recommendations.csv', index=False)
        print("✅ Recommendations exported as 'thane_recommendations.csv'")

# ============================================
# STEP 10: CREATE INDIVIDUAL PINCODE REPORTS
# ============================================

def create_pincode_reports(thane_data, risk_data, pincode_time_series):
    """Create individual reports for top problematic pincodes"""
    print("\n📋 Creating individual pincode reports...")
    
    if risk_data is None or thane_data is None:
        return
    
    # Get top 10 problematic pincodes
    top_problematic = risk_data.sort_values('risk_score', ascending=False).head(10)
    
    for idx, row in top_problematic.iterrows():
        pincode = row['pincode']
        
        # Filter data for this pincode
        pincode_data = thane_data[thane_data['pincode'] == pincode]
        
        if not pincode_data.empty:
            # Create individual report
            report_content = f"""
            PINCODE ANALYSIS REPORT: {pincode}
            {'='*50}
            
            Basic Information:
            • District: Thane
            • Risk Level: {row['risk_level']}
            • Problem Type: {row['problem_type']}
            • Risk Score: {row['risk_score']:.2f}
            
            Statistics:
            • Total Updates: {row['total_sum']:.0f}
            • Daily Average: {row['total_mean']:.2f}
            • Standard Deviation: {row['total_std']:.2f}
            • Child Updates: {row['child_sum']:.0f}
            • Adult Updates: {row['adult_sum']:.0f}
            • Child Ratio: {row['child_ratio']:.1%}
            • Update Frequency: {row['update_frequency']:.2f}
            • Days Active: {row['unique_days']}
            
            Date Range:
            • First Record: {row['first_date']}
            • Last Record: {row['last_date']}
            • Duration: {row['date_range_days']} days
            
            Time Series Summary:
            • Records: {len(pincode_data)}
            • Average Daily Updates: {pincode_data['total_updates'].mean():.2f}
            • Peak Day: {pincode_data.loc[pincode_data['total_updates'].idxmax(), 'date'].strftime('%Y-%m-%d')}
            • Peak Value: {pincode_data['total_updates'].max():.0f}
            
            Pattern Analysis:
            • Most Active Day of Week: {pincode_data.groupby('day_of_week')['total_updates'].sum().idxmax()}
            • Monthly Trend: {pincode_data.groupby('month')['total_updates'].sum().to_dict()}
            
            Recommendations:
            • Priority: {'CRITICAL' if row['risk_level'] == 'Critical' else 'HIGH' if row['risk_level'] == 'High' else 'MEDIUM'}
            • Immediate Actions Needed: {'YES' if row['risk_level'] in ['Critical', 'High'] else 'MONITOR'}
            """
            
            # Save individual report
            filename = f"pincode_{pincode}_report.txt"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(report_content)
    
    print(f"✅ Created individual reports for {len(top_problematic)} pincodes")

# ============================================
# MAIN EXECUTION FUNCTION
# ============================================

def main():
    """Main execution function"""
    print("=" * 100)
    print("THANE DISTRICT: AADHAAR BIOMETRIC FAILURE ANALYSIS SYSTEM")
    print("=" * 100)
    
    try:
        # Step 1: Load and combine datasets
        print("\n[1/10] 📂 Loading and combining datasets...")
        combined_df = load_and_combine_datasets()
        
        # Step 2: Preprocess data
        print("\n[2/10] 🔧 Preprocessing data with duplicate handling...")
        combined_df = preprocess_data(combined_df)
        
        # Step 3: Extract Thane district data
        print("\n[3/10] 📍 Extracting Thane district data...")
        thane_data, pincode_stats = extract_thane_data(combined_df)
        
        if thane_data is None or thane_data.empty:
            print("❌ No Thane data available. Exiting...")
            return
        
        # Step 4: Time series analysis
        print("\n[4/10] 📈 Performing comprehensive time series analysis...")
        time_series_data, pincode_time_series = perform_time_series_analysis(thane_data)
        
        # Step 5: Risk analysis
        print("\n[5/10] ⚠️ Performing risk analysis and clustering...")
        risk_data = perform_risk_analysis(thane_data, pincode_stats)
        
        # Step 6: Create dashboard
        print("\n[6/10] 📊 Creating comprehensive Thane dashboard...")
        dashboard = create_thane_dashboard(thane_data, pincode_stats, time_series_data, 
                                         pincode_time_series, risk_data)
        
        # Step 7: Predict future problems
        print("\n[7/10] 🔮 Predicting future problem areas...")
        predictions_df = predict_future_problems_thane(time_series_data, pincode_time_series, risk_data)
        
        # Step 8: Generate recommendations
        print("\n[8/10] 💡 Generating targeted recommendations...")
        recommendations_df = generate_thane_recommendations(risk_data, predictions_df)
        
        # Step 9: Export analysis report
        print("\n[9/10] 📄 Exporting comprehensive analysis report...")
        export_thane_analysis_report(thane_data, pincode_stats, time_series_data,
                                   risk_data, predictions_df, recommendations_df)
        
        # Step 10: Create individual pincode reports
        print("\n[10/10] 📋 Creating individual pincode reports...")
        create_pincode_reports(thane_data, risk_data, pincode_time_series)
        
        # Final summary
        print("\n" + "=" * 100)
        print("✅ ANALYSIS COMPLETE!")
        print("=" * 100)
        
        print("\n📁 OUTPUT FILES GENERATED:")
        print("1. thane_comprehensive_dashboard.html - Interactive dashboard with 20 visualizations")
        print("2. thane_analysis_report.txt - Detailed analysis report")
        print("3. thane_risk_analysis.csv - Risk analysis data")
        print("4. thane_recommendations.csv - Actionable recommendations")
        print("5. pincode_XXXXXX_report.txt - Individual pincode reports")
        
        print("\n📊 KEY FINDINGS SUMMARY:")
        if thane_data is not None:
            print(f"• Total Thane records analyzed: {len(thane_data):,}")
            print(f"• Unique pincodes in Thane: {thane_data['pincode'].nunique()}")
            print(f"• Total biometric updates: {thane_data['total_updates'].sum():,}")
        
        if risk_data is not None:
            critical_count = (risk_data['risk_level'] == 'Critical').sum()
            high_count = (risk_data['risk_level'] == 'High').sum()
            print(f"• Critical risk pincodes: {critical_count}")
            print(f"• High risk pincodes: {high_count}")
        
        if recommendations_df is not None:
            print(f"• Recommendations generated: {len(recommendations_df)}")
        
        print("\n🚀 NEXT STEPS:")
        print("1. Review thane_analysis_report.txt for detailed findings")
        print("2. Open thane_comprehensive_dashboard.html for interactive visualizations")
        print("3. Implement recommendations from thane_recommendations.csv")
        print("4. Monitor high-risk pincodes identified in individual reports")
        
    except Exception as e:
        print(f"\n❌ ERROR: An error occurred during execution: {str(e)}")
        import traceback
        print(f"\n📝 Error details:")
        print(traceback.format_exc())

# Execute main function
if __name__ == "__main__":
    # Check for required files
    required_files = ['31.csv', '32.csv', '33.csv', '34.csv']
    available_files = [f for f in required_files if os.path.exists(f)]
    
    if not available_files:
        print("❌ ERROR: No CSV files found in the current directory!")
        print("Please ensure you have at least one of these files: 31.csv, 32.csv, 33.csv, 34.csv")
    else:
        print(f"✅ Found {len(available_files)} CSV file(s): {', '.join(available_files)}")
        print("\n🚀 Starting Thane District Biometric Failure Analysis...")
        main()