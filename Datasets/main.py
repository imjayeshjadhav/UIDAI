import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import json

# Set style for better visualization
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# STEP 1: LOAD AND COMBINE DATASETS
# ============================================

def load_and_combine_datasets():
    """Load all CSV files and combine them"""
    files = ['31.csv', '32.csv', '33.csv', '34.csv']
    dataframes = []
    
    for file in files:
        try:
            df = pd.read_csv(file)
            dataframes.append(df)
            print(f"Loaded {file}: {len(df)} rows")
        except FileNotFoundError:
            print(f"Warning: {file} not found. Skipping...")
            continue
    
    if not dataframes:
        raise FileNotFoundError("No CSV files found!")
    
    # Combine all dataframes
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    # Convert date column to datetime
    combined_df['date'] = pd.to_datetime(combined_df['date'], dayfirst=True, errors='coerce')
    
    # Sort by date
    combined_df = combined_df.sort_values('date').reset_index(drop=True)
    
    print(f"\nTotal combined data: {len(combined_df)} rows")
    print(f"Date range: {combined_df['date'].min()} to {combined_df['date'].max()}")
    print(f"Columns: {list(combined_df.columns)}")
    
    return combined_df

# ============================================
# STEP 2: DATA PREPROCESSING
# ============================================

def preprocess_data(df):
    """Clean and preprocess the data"""
    # Create a copy to avoid warnings
    df_clean = df.copy()
    
    # Convert to numeric where possible
    numeric_cols = ['bio_age_5_17', 'bio_age_17_']
    for col in numeric_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    # Calculate total biometric updates
    df_clean['total_updates'] = df_clean['bio_age_5_17'] + df_clean['bio_age_17_']
    
    # Calculate child to adult ratio
    df_clean['child_adult_ratio'] = df_clean['bio_age_5_17'] / (df_clean['bio_age_17_'] + 0.01)  # Avoid division by zero
    
    # Extract month and year for time series analysis
    df_clean['year_month'] = df_clean['date'].dt.to_period('M')
    df_clean['year'] = df_clean['date'].dt.year
    df_clean['month'] = df_clean['date'].dt.month
    
    # Handle missing values
    df_clean = df_clean.dropna(subset=['pincode', 'total_updates'])
    
    print(f"\nData preprocessing complete:")
    print(f"Total records after cleaning: {len(df_clean)}")
    print(f"Missing values in total_updates: {df_clean['total_updates'].isnull().sum()}")
    
    return df_clean

# ============================================
# STEP 3: RISK ZONE CALCULATION
# ============================================

def calculate_risk_zones(df):
    """Calculate biometric load and categorize risk zones"""
    # Aggregate by pincode
    pincode_stats = df.groupby(['state', 'district', 'pincode']).agg({
        'total_updates': ['sum', 'mean', 'std', 'count'],
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    
    # Flatten column names
    pincode_stats.columns = ['state', 'district', 'pincode', 
                            'total_updates_sum', 'total_updates_mean', 
                            'total_updates_std', 'record_count',
                            'child_updates', 'adult_updates']
    
    # Calculate biometric load (normalized)
    pincode_stats['biometric_load'] = pincode_stats['total_updates_sum'] / pincode_stats['record_count']
    
    # Categorize risk zones using percentiles
    load_50 = pincode_stats['biometric_load'].quantile(0.50)
    load_75 = pincode_stats['biometric_load'].quantile(0.75)
    load_90 = pincode_stats['biometric_load'].quantile(0.90)
    
    def categorize_risk(load):
        if load >= load_90:
            return 'Critical Risk'
        elif load >= load_75:
            return 'High Risk'
        elif load >= load_50:
            return 'Medium Risk'
        else:
            return 'Low Risk'
    
    pincode_stats['risk_zone'] = pincode_stats['biometric_load'].apply(categorize_risk)
    
    # Calculate problem type
    def categorize_problem_type(row):
        child_ratio = row['child_updates'] / (row['total_updates_sum'] + 0.01)
        adult_ratio = row['adult_updates'] / (row['total_updates_sum'] + 0.01)
        
        if child_ratio > 0.7:
            return 'Child-Heavy Failure'
        elif adult_ratio > 0.7:
            return 'Adult-Heavy Failure'
        elif row['biometric_load'] > load_75:
            return 'All-Age Failure'
        else:
            return 'Stable'
    
    pincode_stats['problem_type'] = pincode_stats.apply(categorize_problem_type, axis=1)
    
    return pincode_stats

# ============================================
# STEP 4: THANE DISTRICT ANALYSIS
# ============================================

def analyze_thane_district(df):
    """Extract and analyze Thane district data"""
    thane_data = df[df['district'].str.contains('Thane', case=False, na=False)].copy()
    
    if thane_data.empty:
        print("No data found for Thane district. Checking for similar names...")
        # Try to find districts containing 'thane' in any case
        thane_data = df[df['district'].str.contains('thane', case=False, na=False)]
    
    print(f"\nThane District Analysis:")
    print(f"Number of records: {len(thane_data)}")
    print(f"Number of unique pincodes: {thane_data['pincode'].nunique()}")
    print(f"Date range: {thane_data['date'].min()} to {thane_data['date'].max()}")
    
    return thane_data

# ============================================
# STEP 5: CREATE COMPREHENSIVE DASHBOARD
# ============================================

def create_dashboard(combined_df, pincode_stats, thane_data):
    fig = make_subplots(
        rows=4, cols=3,
        subplot_titles=(
            '1. Biometric Load Distribution (All India)',
            '2. Risk Zone Distribution',
            '3. Problem Type Classification',
            '4. Top 15 High Risk Pincodes',
            '5. Child vs Adult Updates Ratio',
            '6. Monthly Trend (All India)',
            '7. Thane District: Top Pincodes',
            '8. Thane: Monthly Trend',
            '9. Thane: Risk Zone Distribution',
            '10. State-wise Risk Distribution',
            '11. Correlation Heatmap',
            '12. Failure Pattern Analysis'
        ),
        specs=[
            [{'type': 'xy'}, {'type': 'pie'}, {'type': 'xy'}],
            [{'type': 'xy'}, {'type': 'xy'}, {'type': 'xy'}],
            [{'type': 'xy'}, {'type': 'xy'}, {'type': 'pie'}],
            [{'type': 'xy'}, {'type': 'heatmap'}, {'type': 'xy'}]
        ],
        vertical_spacing=0.08,
        horizontal_spacing=0.1
    )

    # 1 Histogram
    fig.add_trace(go.Histogram(x=pincode_stats['biometric_load'], nbinsx=50), row=1, col=1)

    # 2 Pie
    risk_counts = pincode_stats['risk_zone'].value_counts()
    fig.add_trace(go.Pie(labels=risk_counts.index, values=risk_counts.values, hole=0.3), row=1, col=2)

    # 3 Bar
    problem_counts = pincode_stats['problem_type'].value_counts()
    fig.add_trace(go.Bar(x=problem_counts.index, y=problem_counts.values), row=1, col=3)

    # 4 Top 15
    top_high_risk = pincode_stats.sort_values('biometric_load', ascending=False).head(15)
    fig.add_trace(go.Bar(x=top_high_risk['pincode'].astype(str), y=top_high_risk['biometric_load']), row=2, col=1)

    # 5 Scatter
    fig.add_trace(
        go.Scatter(
            x=pincode_stats['adult_updates'],
            y=pincode_stats['child_updates'],
            mode='markers',
            marker=dict(color=pincode_stats['biometric_load'], colorscale='Viridis', showscale=True)
        ),
        row=2, col=2
    )

    # 6 Monthly trend
    monthly_trend = combined_df.groupby('year_month')['total_updates'].sum().reset_index()
    monthly_trend['year_month'] = monthly_trend['year_month'].astype(str)
    fig.add_trace(go.Scatter(x=monthly_trend['year_month'], y=monthly_trend['total_updates'], mode='lines+markers'), row=2, col=3)

    # 7 Thane bars
    if not thane_data.empty:
        thane_pincode_stats = pincode_stats[pincode_stats['district'].str.contains('Thane', case=False, na=False)]
        if not thane_pincode_stats.empty:
            fig.add_trace(go.Bar(x=thane_pincode_stats['pincode'].astype(str), y=thane_pincode_stats['biometric_load']), row=3, col=1)

    # 8 Thane monthly
    if not thane_data.empty:
        thane_monthly = thane_data.groupby('year_month')['total_updates'].sum().reset_index()
        thane_monthly['year_month'] = thane_monthly['year_month'].astype(str)
        fig.add_trace(go.Scatter(x=thane_monthly['year_month'], y=thane_monthly['total_updates'], mode='lines+markers'), row=3, col=2)

    # 9 Thane pie
    if not thane_data.empty and 'thane_pincode_stats' in locals():
        thane_risk_counts = thane_pincode_stats['risk_zone'].value_counts()
        fig.add_trace(go.Pie(labels=thane_risk_counts.index, values=thane_risk_counts.values), row=3, col=3)

    # 10 State-wise bar with colorscale
    state_stats = pincode_stats.groupby('state').agg({'biometric_load':'mean','pincode':'count'}).reset_index()
    fig.add_trace(
        go.Bar(
            x=state_stats['state'],
            y=state_stats['biometric_load'],
            marker=dict(color=state_stats['biometric_load'], colorscale='Reds'),
            text=state_stats['pincode'],
            textposition='outside'
        ),
        row=4, col=1
    )

    # 11 Heatmap
    corr_data = combined_df[['bio_age_5_17','bio_age_17_','total_updates','month']].corr()
    fig.add_trace(go.Heatmap(z=corr_data.values, x=corr_data.columns, y=corr_data.columns), row=4, col=2)

    # 12 Pattern bar
    pattern_data = pincode_stats.groupby('problem_type').agg({'biometric_load':'mean','pincode':'count'}).reset_index()
    fig.add_trace(go.Bar(x=pattern_data['problem_type'], y=pattern_data['biometric_load']), row=4, col=3)

    fig.update_layout(
        title="AADHAAR BIOMETRIC UPDATE FAILURE ANALYSIS DASHBOARD",
        height=1800,
        width=1600,
        showlegend=False,
        template="plotly_white"
    )

    fig.write_html("biometric_analysis_dashboard.html")
    print("Dashboard saved as biometric_analysis_dashboard.html")
    return fig

# ============================================
# STEP 6: PREDICT FUTURE PROBLEM AREAS
# ============================================

def predict_future_problems(combined_df, pincode_stats):
    """Identify pincodes with rising biometric update trends"""
    
    # Calculate monthly trends for each pincode
    monthly_pincode = combined_df.groupby(['pincode', 'year_month']).agg({
        'total_updates': 'sum'
    }).reset_index()
    
    # Calculate growth rate for each pincode
    future_risk_pincodes = []
    
    for pincode in monthly_pincode['pincode'].unique():
        pincode_data = monthly_pincode[monthly_pincode['pincode'] == pincode]
        
        if len(pincode_data) >= 3:  # Need at least 3 months of data
            # Calculate month-over-month growth
            pincode_data = pincode_data.sort_values('year_month')
            pincode_data['growth_rate'] = pincode_data['total_updates'].pct_change()
            
            # Check if last 2 months show growth > 20%
            recent_growth = pincode_data['growth_rate'].tail(2).mean()
            
            if recent_growth > 0.2:  # 20% growth threshold
                district_info = combined_df[combined_df['pincode'] == pincode].iloc[0]
                future_risk_pincodes.append({
                    'pincode': pincode,
                    'district': district_info['district'],
                    'state': district_info['state'],
                    'recent_growth': recent_growth,
                    'current_load': pincode_data['total_updates'].iloc[-1],
                    'trend': 'Rising'
                })
    
    future_risk_df = pd.DataFrame(future_risk_pincodes)
    
    if not future_risk_df.empty:
        future_risk_df = future_risk_df.sort_values('recent_growth', ascending=False)
    
    return future_risk_df

# ============================================
# STEP 7: GENERATE RECOMMENDATIONS
# ============================================

def generate_recommendations(pincode_stats, thane_data, future_risk_df):
    """Generate targeted recommendations based on analysis"""
    
    recommendations = []
    
    # Recommendations for Thane district
    if not thane_data.empty:
        thane_high_risk = pincode_stats[
            (pincode_stats['district'].str.contains('Thane', case=False, na=False)) &
            (pincode_stats['risk_zone'].isin(['High Risk', 'Critical Risk']))
        ]
        
        for _, row in thane_high_risk.iterrows():
            if row['problem_type'] == 'Adult-Heavy Failure':
                rec = {
                    'pincode': row['pincode'],
                    'problem': 'Adult-Heavy Failure',
                    'recommendation': 'Implement face/iris authentication, relax fingerprint matching thresholds',
                    'priority': 'High',
                    'estimated_impact': 'Reduce failures by 40-60%'
                }
            elif row['problem_type'] == 'Child-Heavy Failure':
                rec = {
                    'pincode': row['pincode'],
                    'problem': 'Child-Heavy Failure',
                    'recommendation': 'Train operators on child biometric capture, upgrade to pediatric-friendly scanners',
                    'priority': 'High',
                    'estimated_impact': 'Reduce failures by 50-70%'
                }
            elif row['problem_type'] == 'All-Age Failure':
                rec = {
                    'pincode': row['pincode'],
                    'problem': 'All-Age Failure',
                    'recommendation': 'Audit center equipment, replace outdated biometric devices',
                    'priority': 'Critical',
                    'estimated_impact': 'Reduce failures by 60-80%'
                }
            else:
                continue
            
            recommendations.append(rec)
    
    # Recommendations for future risk areas
    for _, row in future_risk_df.iterrows():
        rec = {
            'pincode': row['pincode'],
            'problem': f"Rising trend ({row['recent_growth']*100:.1f}% growth)",
            'recommendation': 'Schedule preventive maintenance, deploy temporary enrollment camps',
            'priority': 'Medium',
            'estimated_impact': 'Prevent failure spike'
        }
        recommendations.append(rec)
    
    return pd.DataFrame(recommendations)

# ============================================
# STEP 8: EXPORT ANALYSIS REPORT
# ============================================

def export_analysis_report(combined_df, pincode_stats, thane_data, 
                          future_risk_df, recommendations_df):
    """Export comprehensive analysis to output.txt"""
    
    with open('output.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("AADHAAR BIOMETRIC UPDATE FAILURE ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Records Analyzed: {len(combined_df):,}\n")
        f.write(f"Unique Pincodes: {combined_df['pincode'].nunique():,}\n")
        f.write(f"States Covered: {combined_df['state'].nunique():,}\n")
        f.write(f"Date Range: {combined_df['date'].min()} to {combined_df['date'].max()}\n\n")
        
        f.write("OVERALL STATISTICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total Biometric Updates: {combined_df['total_updates'].sum():,}\n")
        f.write(f"Child Updates (5-17): {combined_df['bio_age_5_17'].sum():,}\n")
        f.write(f"Adult Updates (17+): {combined_df['bio_age_17_'].sum():,}\n")
        f.write(f"Average Daily Updates: {combined_df['total_updates'].mean():.1f}\n\n")
        
        f.write("RISK ZONE DISTRIBUTION\n")
        f.write("-" * 40 + "\n")
        risk_dist = pincode_stats['risk_zone'].value_counts()
        for zone, count in risk_dist.items():
            percentage = (count / len(pincode_stats)) * 100
            f.write(f"{zone}: {count:,} pincodes ({percentage:.1f}%)\n")
        f.write("\n")
        
        f.write("PROBLEM TYPE DISTRIBUTION\n")
        f.write("-" * 40 + "\n")
        problem_dist = pincode_stats['problem_type'].value_counts()
        for problem, count in problem_dist.items():
            percentage = (count / len(pincode_stats)) * 100
            f.write(f"{problem}: {count:,} pincodes ({percentage:.1f}%)\n")
        f.write("\n")
        
        # Thane District Analysis
        if not thane_data.empty:
            f.write("THANE DISTRICT DETAILED ANALYSIS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Total Thane Records: {len(thane_data):,}\n")
            f.write(f"Unique Pincodes in Thane: {thane_data['pincode'].nunique():,}\n")
            f.write(f"Total Updates in Thane: {thane_data['total_updates'].sum():,}\n")
            
            thane_pincodes = pincode_stats[
                pincode_stats['district'].str.contains('Thane', case=False, na=False)
            ]
            
            if not thane_pincodes.empty:
                f.write(f"\nThane Pincodes by Risk Zone:\n")
                thane_risk = thane_pincodes['risk_zone'].value_counts()
                for zone, count in thane_risk.items():
                    f.write(f"  {zone}: {count} pincodes\n")
                
                f.write(f"\nTop 5 High-Risk Pincodes in Thane:\n")
                top_thane = thane_pincodes.sort_values('biometric_load', ascending=False).head(5)
                for _, row in top_thane.iterrows():
                    f.write(f"  Pincode {row['pincode']}: Load={row['biometric_load']:.2f}, "
                           f"Risk={row['risk_zone']}, Problem={row['problem_type']}\n")
            f.write("\n")
        
        # Future Risk Areas
        if not future_risk_df.empty:
            f.write("FUTURE RISK AREAS (PREDICTED)\n")
            f.write("-" * 40 + "\n")
            f.write(f"Pincodes with rising trends: {len(future_risk_df)}\n\n")
            for _, row in future_risk_df.head(10).iterrows():
                f.write(f"Pincode {row['pincode']} ({row['district']}, {row['state']}):\n")
                f.write(f"  Growth Rate: {row['recent_growth']*100:.1f}%\n")
                f.write(f"  Current Load: {row['current_load']:.0f}\n")
                f.write(f"  Action Required: Immediate monitoring\n\n")
        
        # Recommendations
        if not recommendations_df.empty:
            f.write("RECOMMENDATIONS\n")
            f.write("-" * 40 + "\n")
            f.write("Targeted Interventions for High-Risk Areas:\n\n")
            
            for _, rec in recommendations_df.iterrows():
                f.write(f"Pincode {rec['pincode']}:\n")
                f.write(f"  Problem: {rec['problem']}\n")
                f.write(f"  Recommendation: {rec['recommendation']}\n")
                f.write(f"  Priority: {rec['priority']}\n")
                f.write(f"  Expected Impact: {rec['estimated_impact']}\n")
                f.write(f"  {'-'*60}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ANALYSIS COMPLETE\n")
        f.write("=" * 80 + "\n")
    
    print("Analysis report exported to 'output.txt'")

# ============================================
# STEP 9: CREATE TIME SERIES VISUALIZATION FOR THANE
# ============================================

def create_thane_timeseries(thane_data):
    """Create detailed time series visualization for Thane district"""
    
    if thane_data.empty:
        print("No Thane data available for time series analysis")
        return None
    
    # Aggregate by date for Thane
    thane_daily = thane_data.groupby('date').agg({
        'total_updates': 'sum',
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    
    # Create figure
    fig = go.Figure()
    
    # Add traces
    fig.add_trace(go.Scatter(
        x=thane_daily['date'],
        y=thane_daily['total_updates'],
        mode='lines+markers',
        name='Total Updates',
        line=dict(width=3, color='royalblue'),
        fill='tozeroy',
        fillcolor='rgba(65, 105, 225, 0.2)'
    ))
    
    fig.add_trace(go.Scatter(
        x=thane_daily['date'],
        y=thane_daily['bio_age_5_17'],
        mode='lines',
        name='Child Updates (5-17)',
        line=dict(width=2, color='lightcoral', dash='dot')
    ))
    
    fig.add_trace(go.Scatter(
        x=thane_daily['date'],
        y=thane_daily['bio_age_17_'],
        mode='lines',
        name='Adult Updates (17+)',
        line=dict(width=2, color='seagreen', dash='dash')
    ))
    
    # Update layout
    fig.update_layout(
        title={
            'text': 'THANE DISTRICT: BIOMETRIC UPDATE TIME SERIES',
            'font': {'size': 24}
        },
        xaxis_title="Date",
        yaxis_title="Number of Updates",
        template="plotly_white",
        hovermode="x unified",
        height=500,
        width=1200,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Add trendline
    z = np.polyfit(range(len(thane_daily)), thane_daily['total_updates'], 1)
    p = np.poly1d(z)
    
    fig.add_trace(go.Scatter(
        x=thane_daily['date'],
        y=p(range(len(thane_daily))),
        mode='lines',
        name='Trend Line',
        line=dict(width=3, color='red', dash='dash')
    ))
    
    # Add annotations for peaks
    max_idx = thane_daily['total_updates'].idxmax()
    fig.add_annotation(
        x=thane_daily.loc[max_idx, 'date'],
        y=thane_daily.loc[max_idx, 'total_updates'],
        text="Peak Demand",
        showarrow=True,
        arrowhead=2,
        ax=0,
        ay=-40
    )
    
    # Save figure
    fig.write_html("thane_timeseries_analysis.html")
    print("Thane time series analysis saved as 'thane_timeseries_analysis.html'")
    
    return fig

# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """Main execution function"""
    
    print("=" * 80)
    print("AADHAAR BIOMETRIC UPDATE ANALYSIS SYSTEM")
    print("=" * 80)
    
    # Step 1: Load data
    print("\n[1/8] Loading datasets...")
    combined_df = load_and_combine_datasets()
    
    # Step 2: Preprocess
    print("\n[2/8] Preprocessing data...")
    combined_df = preprocess_data(combined_df)
    
    # Step 3: Calculate risk zones
    print("\n[3/8] Calculating risk zones...")
    pincode_stats = calculate_risk_zones(combined_df)
    
    # Step 4: Analyze Thane district
    print("\n[4/8] Analyzing Thane district...")
    thane_data = analyze_thane_district(combined_df)
    
    # Step 5: Create dashboard
    print("\n[5/8] Creating comprehensive dashboard...")
    dashboard = create_dashboard(combined_df, pincode_stats, thane_data)
    
    # Step 6: Predict future problems
    print("\n[6/8] Predicting future problem areas...")
    future_risk_df = predict_future_problems(combined_df, pincode_stats)
    
    # Step 7: Generate recommendations
    print("\n[7/8] Generating recommendations...")
    recommendations_df = generate_recommendations(pincode_stats, thane_data, future_risk_df)
    
    # Step 8: Create Thane time series
    print("\n[8/8] Creating Thane time series visualization...")
    thane_timeseries = create_thane_timeseries(thane_data)
    
    # Export analysis report
    print("\nExporting analysis report...")
    export_analysis_report(combined_df, pincode_stats, thane_data, 
                          future_risk_df, recommendations_df)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nOutput Files Created:")
    print("1. biometric_analysis_dashboard.html - Complete dashboard")
    print("2. thane_timeseries_analysis.html - Thane district time series")
    print("3. output.txt - Detailed analysis report")
    
    # Display summary statistics
    print("\nSUMMARY STATISTICS:")
    print(f"Total pincodes analyzed: {len(pincode_stats)}")
    print(f"High/Critical Risk pincodes: {len(pincode_stats[pincode_stats['risk_zone'].isin(['High Risk', 'Critical Risk'])])}")
    
    if not thane_data.empty:
        print(f"Thane district pincodes: {thane_data['pincode'].nunique()}")
    
    if not future_risk_df.empty:
        print(f"Future risk pincodes identified: {len(future_risk_df)}")

# Execute main function
if __name__ == "__main__":
    main()