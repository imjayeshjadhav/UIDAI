from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
import os
from datetime import datetime
import io
import base64
from typing import Dict, List, Optional
from state import generate_state_graphs, calculate_state_summary

app = FastAPI()

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global dataset variable
df = None

def load_dataset():
    """Load and clean the dataset"""
    global df
    try:
        df = pd.read_csv('biometric.csv')
        
        # Clean data - normalize state and district names
        df['state'] = df['state'].str.strip().str.title()
        df['district'] = df['district'].str.strip().str.title()
        df['pincode'] = df['pincode'].astype(str).str.strip()
        df['date'] = pd.to_datetime(df['date'])
        
        # Handle missing values
        df = df.dropna(subset=['state', 'district', 'pincode'])
        
        # Fill numeric columns with 0 if NaN
        numeric_cols = ['bio_age_5_17', 'bio_age_17_']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            
        print(f"Dataset loaded: {len(df)} records")
        print(f"Unique states: {df['state'].nunique()}")
        print(f"Sample districts: {df['district'].unique()[:10]}")
        return True
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return False

def filter_data(state: str, district: str = None, pincode: str = None, date: str = None):
    """Filter dataset by location parameters"""
    filtered_df = df[df['state'] == state]
    
    if district:
        filtered_df = filtered_df[filtered_df['district'] == district]
    
    if pincode:
        filtered_df = filtered_df[filtered_df['pincode'] == pincode]
    
    if date:
        try:
            date_obj = pd.to_datetime(date).date()
            filtered_df = filtered_df[filtered_df['date'].dt.date == date_obj]
        except:
            pass
    
    return filtered_df

def aggregate_data(filtered_df):
    """Aggregate data by removing duplicates and averaging values"""
    # Group by date and average the values
    agg_df = filtered_df.groupby('date').agg({
        'bio_age_5_17': 'mean',
        'bio_age_17_': 'mean'
    }).reset_index()
    
    return agg_df

def generate_graphs(filtered_df, state: str, district: str, pincode: str):
    """Generate analysis graphs"""
    graphs = []
    
    # Aggregate data
    agg_df = aggregate_data(filtered_df)
    
    if len(agg_df) == 0:
        return []
    
    # Set professional matplotlib style
    plt.style.use('default')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10
    
    # 1. Age Group Comparison Bar Chart
    plt.figure(figsize=(12, 7))
    age_totals = [agg_df['bio_age_5_17'].sum(), agg_df['bio_age_17_'].sum()]
    age_labels = ['Age 5-17', 'Age 17+']
    
    # Professional color scheme
    colors = ['#2563eb', '#7c3aed']
    bars = plt.bar(age_labels, age_totals, color=colors, alpha=0.8, edgecolor='white', linewidth=2)
    
    plt.title(f'Biometric Updates by Age Group - {pincode}', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Total Updates', fontsize=12, fontweight='medium')
    plt.grid(axis='y', alpha=0.2, linestyle='--')
    
    # Add value labels on bars with better formatting
    for bar, value in zip(bars, age_totals):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(age_totals)*0.02,
                f'{int(value):,}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('age_comparison.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'age-comparison', 'title': 'Age Group Analysis', 'file': 'age_comparison.png'})
    
    # 2. Enhanced Trend Over Time Line Chart
    if len(agg_df) > 1:
        plt.figure(figsize=(14, 7))
        agg_df['total_updates'] = agg_df['bio_age_5_17'] + agg_df['bio_age_17_']
        
        # Create gradient effect
        plt.plot(agg_df['date'], agg_df['total_updates'], marker='o', linewidth=3, 
                markersize=6, color='#2563eb', markerfacecolor='white', markeredgewidth=2)
        
        # Add area fill
        plt.fill_between(agg_df['date'], agg_df['total_updates'], alpha=0.2, color='#2563eb')
        
        plt.title(f'Biometric Updates Trend - {pincode}', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Date', fontsize=12, fontweight='medium')
        plt.ylabel('Total Updates', fontsize=12, fontweight='medium')
        plt.grid(True, alpha=0.2, linestyle='--')
        plt.xticks(rotation=45)
        
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        plt.tight_layout()
        plt.savefig('trend_analysis.png', dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        graphs.append({'id': 'trend-analysis', 'title': 'Temporal Trend Analysis', 'file': 'trend_analysis.png'})
    
    # 3. Enhanced Stacked Area Chart
    if len(agg_df) > 1:
        plt.figure(figsize=(14, 7))
        
        # Professional gradient colors
        colors = ['#3b82f6', '#8b5cf6']
        
        plt.fill_between(agg_df['date'], 0, agg_df['bio_age_5_17'], 
                        alpha=0.8, color=colors[0], label='Age 5-17')
        plt.fill_between(agg_df['date'], agg_df['bio_age_5_17'], 
                        agg_df['bio_age_5_17'] + agg_df['bio_age_17_'], 
                        alpha=0.8, color=colors[1], label='Age 17+')
        
        plt.title(f'Load Distribution Over Time - {pincode}', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Date', fontsize=12, fontweight='medium')
        plt.ylabel('Updates Count', fontsize=12, fontweight='medium')
        plt.legend(frameon=False, fontsize=11)
        plt.grid(True, alpha=0.2, linestyle='--')
        plt.xticks(rotation=45)
        
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        plt.tight_layout()
        plt.savefig('load_distribution.png', dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        graphs.append({'id': 'load-distribution', 'title': 'Load Distribution Analysis', 'file': 'load_distribution.png'})
    
    # 4. Risk Assessment Gauge Chart
    risk_score = calculate_risk_score_simple(agg_df)
    plt.figure(figsize=(10, 6))
    
    # Create gauge chart
    theta = np.linspace(0, np.pi, 100)
    r = np.ones_like(theta)
    
    # Color segments
    colors_gauge = ['#22c55e', '#eab308', '#f97316', '#ef4444']
    segments = [25, 50, 75, 100]
    
    for i, (start, color) in enumerate(zip([0, 25, 50, 75], colors_gauge)):
        end = segments[i]
        mask = (theta >= start * np.pi / 100) & (theta <= end * np.pi / 100)
        plt.fill_between(theta[mask], 0, r[mask], color=color, alpha=0.7)
    
    # Risk score needle
    needle_angle = risk_score * np.pi / 100
    plt.arrow(needle_angle, 0, 0, 0.8, head_width=0.05, head_length=0.1, 
             fc='black', ec='black', linewidth=3)
    
    plt.title(f'Risk Assessment Score: {risk_score}/100', fontsize=16, fontweight='bold', pad=20)
    plt.axis('equal')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('risk_gauge.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'risk-gauge', 'title': 'Risk Assessment Gauge', 'file': 'risk_gauge.png'})
    
    return graphs

def calculate_risk_score_simple(agg_df):
    """Calculate simplified risk score"""
    if len(agg_df) == 0:
        return 0
    
    total_load = (agg_df['bio_age_5_17'].sum() + agg_df['bio_age_17_'].sum())
    base_score = min(80, (total_load / 1000) * 20)
    
    # Add trend factor
    if len(agg_df) > 3:
        recent_avg = agg_df.tail(3)['bio_age_5_17'].mean() + agg_df.tail(3)['bio_age_17_'].mean()
        overall_avg = agg_df['bio_age_5_17'].mean() + agg_df['bio_age_17_'].mean()
        trend_factor = (recent_avg / overall_avg - 1) * 20 if overall_avg > 0 else 0
        base_score += trend_factor
    
    return max(0, min(100, int(base_score)))

def calculate_summary(filtered_df):
    """Calculate summary statistics"""
    agg_df = aggregate_data(filtered_df)
    
    if len(agg_df) == 0:
        return {
            'total_load': 0,
            'capacity_percentage': 0,
            'load_level': 'unknown',
            'risk_status': 'unknown',
            'risk_score': 0,
            'centers': 0,
            'services': 0,
            'avg_wait_time': 0
        }
    
    total_5_17 = agg_df['bio_age_5_17'].sum()
    total_17_plus = agg_df['bio_age_17_'].sum()
    total_load = total_5_17 + total_17_plus
    
    # Calculate capacity percentage (assuming max capacity of 10000)
    max_capacity = 10000
    capacity_percentage = min(int((total_load / max_capacity) * 100), 100)
    
    # Calculate load level
    if total_load > 8000:
        load_level = 'critical'
    elif total_load > 5000:
        load_level = 'high'
    elif total_load > 2000:
        load_level = 'moderate'
    else:
        load_level = 'low'
    
    # Calculate risk status
    risk_score = calculate_risk_score_simple(agg_df)
    if risk_score > 80:
        risk_status = 'critical'
    elif risk_score > 60:
        risk_status = 'high'
    elif risk_score > 40:
        risk_status = 'moderate'
    else:
        risk_status = 'low'
    
    return {
        'total_load': int(total_load),
        'capacity_percentage': capacity_percentage,
        'load_level': load_level,
        'risk_status': risk_status,
        'risk_score': risk_score,
        'centers': 1,  # Simplified
        'services': 2,  # Simplified
        'avg_wait_time': min(120, int(total_load / 100))  # Simplified calculation
    }

# Multi-level visualization endpoints

@app.get("/api/national-view")
async def get_national_view():
    """Get national level data for India map visualization"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    # First, calculate total age groups across all data
    total_age_5_17 = df['bio_age_5_17'].sum()
    total_age_17_plus = df['bio_age_17_'].sum()
    grand_total = total_age_5_17 + total_age_17_plus
    
    # Calculate percentage by state
    state_data = df.groupby('state').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum',
        'pincode': 'nunique'
    }).reset_index()
    
    state_data['total_entries'] = state_data['bio_age_5_17'] + state_data['bio_age_17_']
    
    # Calculate percentage: (state total / grand total) * 100
    state_data['danger_percentage'] = (state_data['total_entries'] / grand_total * 100) if grand_total > 0 else 0
    
    # Format for frontend
    national_data = []
    for _, row in state_data.iterrows():
        danger_pct = round(row['danger_percentage'], 2)
        national_data.append({
            'state': row['state'],
            'danger_percentage': danger_pct,
            'total_entries': int(row['total_entries']),
            'pincode_count': int(row['pincode']),
            'age_5_17': int(row['bio_age_5_17']),
            'age_17_plus': int(row['bio_age_17_']),
            'risk_level': 'critical' if danger_pct > 10 else 
                         'high' if danger_pct > 5 else 
                         'moderate' if danger_pct > 2 else 'low'
        })
    
    return {'data': national_data, 'grand_total': int(grand_total)}

@app.get("/api/state-districts/{state}")
async def get_state_districts(state: str):
    """Get district-wise data for a state with percentage calculation"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    print(f"Fetching districts for state: {state}")
    print(f"Available states in dataset: {df['state'].unique()[:10]}")
    
    # Try exact match first
    state_df = df[df['state'] == state]
    
    # If no match, try case-insensitive
    if len(state_df) == 0:
        state_df = df[df['state'].str.lower() == state.lower()]
    
    if len(state_df) == 0:
        print(f"State not found: {state}")
        raise HTTPException(status_code=404, detail=f"State '{state}' not found in dataset")
    
    print(f"Found {len(state_df)} records for state {state}")
    
    # Calculate state total
    state_total = state_df['bio_age_5_17'].sum() + state_df['bio_age_17_'].sum()
    print(f"State total: {state_total}")
    
    # Group by district
    district_data = state_df.groupby('district').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum',
        'pincode': 'nunique'
    }).reset_index()
    
    print(f"Found {len(district_data)} districts")
    print(f"Sample districts: {district_data['district'].head().tolist()}")
    
    district_data['total_entries'] = district_data['bio_age_5_17'] + district_data['bio_age_17_']
    
    # Calculate percentage: (district total / state total) * 100
    district_data['percentage'] = (district_data['total_entries'] / state_total * 100) if state_total > 0 else 0
    
    # Sort by percentage descending
    district_data = district_data.sort_values('percentage', ascending=False)
    
    districts = []
    for _, row in district_data.iterrows():
        pct = round(row['percentage'], 2)
        districts.append({
            'district': row['district'],
            'percentage': pct,
            'total_entries': int(row['total_entries']),
            'age_5_17': int(row['bio_age_5_17']),
            'age_17_plus': int(row['bio_age_17_']),
            'pincode_count': int(row['pincode']),
            'risk_level': 'critical' if pct > 15 else 
                         'high' if pct > 10 else 
                         'moderate' if pct > 5 else 'safe'
        })
    
    print(f"Returning {len(districts)} districts")
    
    return {
        'state': state,
        'state_total': int(state_total),
        'districts': districts
    }

@app.get("/api/state/{state}")
async def get_state_data(state: str):
    """Get comprehensive state-level data with graphs"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    state_df = df[df['state'] == state]
    if len(state_df) == 0:
        raise HTTPException(status_code=404, detail="State not found")
    
    try:
        # Generate graphs
        graphs = generate_state_graphs(df, state)
        
        # Calculate summary
        summary = calculate_state_summary(df, state)
        
        return {
            'state': state,
            'summary': summary,
            'graphs': graphs
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate state data: {str(e)}")

@app.get("/api/state-view/{state}")
async def get_state_view(state: str):
    """Get state level data showing top cities by danger percentage"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    state_df = df[df['state'] == state]
    if len(state_df) == 0:
        raise HTTPException(status_code=404, detail="State not found")
    
    # Group by district (city level)
    city_data = state_df.groupby('district').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum',
        'pincode': 'nunique'
    }).reset_index()
    
    city_data['total_entries'] = city_data['bio_age_5_17'] + city_data['bio_age_17_']
    city_data['danger_percentage'] = np.minimum(100, (city_data['total_entries'] / 1000) * 10)
    
    # Get top 10 cities by danger percentage
    top_cities = city_data.nlargest(10, 'danger_percentage')
    
    cities = []
    for _, row in top_cities.iterrows():
        cities.append({
            'city': row['district'],
            'danger_percentage': round(row['danger_percentage'], 2),
            'total_entries': int(row['total_entries']),
            'pincode_count': int(row['pincode']),
            'risk_level': 'critical' if row['danger_percentage'] > 70 else 
                         'high' if row['danger_percentage'] > 50 else 
                         'moderate' if row['danger_percentage'] > 30 else 'low'
        })
    
    return {'state': state, 'cities': cities}

@app.get("/api/city-view/{state}/{city}")
async def get_city_view(state: str, city: str):
    """Get city level data showing pincodes with bubble/bar chart data"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    city_df = df[(df['state'] == state) & (df['district'] == city)]
    if len(city_df) == 0:
        raise HTTPException(status_code=404, detail="City not found")
    
    # Group by pincode
    pincode_data = city_df.groupby('pincode').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    
    pincode_data['total_entries'] = pincode_data['bio_age_5_17'] + pincode_data['bio_age_17_']
    pincode_data['danger_percentage'] = np.minimum(100, (pincode_data['total_entries'] / 100) * 10)
    
    # Determine dominant age group
    pincode_data['dominant_age_group'] = pincode_data.apply(
        lambda row: '5-17' if row['bio_age_5_17'] > row['bio_age_17_'] else '17+', axis=1
    )
    
    pincodes = []
    for _, row in pincode_data.iterrows():
        pincodes.append({
            'pincode': row['pincode'],
            'danger_percentage': round(row['danger_percentage'], 2),
            'total_entries': int(row['total_entries']),
            'dominant_age_group': row['dominant_age_group'],
            'age_5_17': int(row['bio_age_5_17']),
            'age_17_plus': int(row['bio_age_17_'])
        })
    
    chart_type = 'bar' if len(pincodes) < 20 else 'bubble'
    
    return {
        'state': state,
        'city': city,
        'chart_type': chart_type,
        'pincodes': pincodes
    }

@app.get("/api/pincode-dashboard/{state}/{city}/{pincode}")
async def get_pincode_dashboard(state: str, city: str, pincode: str):
    """Get comprehensive pincode dashboard data"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    pincode_df = df[(df['state'] == state) & (df['district'] == city) & (df['pincode'] == pincode)]
    if len(pincode_df) == 0:
        raise HTTPException(status_code=404, detail="Pincode not found")
    
    # Temporal analysis - group by month
    pincode_df['month'] = pincode_df['date'].dt.to_period('M')
    monthly_data = pincode_df.groupby('month').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    
    monthly_data['month_str'] = monthly_data['month'].astype(str)
    monthly_data['total'] = monthly_data['bio_age_5_17'] + monthly_data['bio_age_17_']
    
    # Spike detection
    mean_entries = monthly_data['total'].mean()
    std_entries = monthly_data['total'].std()
    spike_threshold = mean_entries + 2 * std_entries
    
    monthly_data['is_spike'] = monthly_data['total'] > spike_threshold
    spike_months = monthly_data[monthly_data['is_spike']]['month_str'].tolist()
    
    # Risk calculations
    total_entries = pincode_df['bio_age_5_17'].sum() + pincode_df['bio_age_17_'].sum()
    risk_score = min(100, int((total_entries / 500) * 30 + len(spike_months) * 15))
    
    # Dominant age group analysis
    total_5_17 = pincode_df['bio_age_5_17'].sum()
    total_17_plus = pincode_df['bio_age_17_'].sum()
    dominant_age = '5-17' if total_5_17 > total_17_plus else '17+'
    
    # Format temporal data
    temporal_data = []
    for _, row in monthly_data.iterrows():
        temporal_data.append({
            'month': row['month_str'],
            'age_5_17': int(row['bio_age_5_17']),
            'age_17_plus': int(row['bio_age_17_']),
            'total': int(row['total']),
            'is_spike': bool(row['is_spike'])
        })
    
    # Risk metrics
    risk_metrics = {
        'risk_score': risk_score,
        'spike_frequency': len(spike_months),
        'total_entries': int(total_entries),
        'dominant_age_group': dominant_age,
        'avg_monthly_load': int(mean_entries),
        'risk_level': 'critical' if risk_score > 80 else 
                     'high' if risk_score > 60 else 
                     'moderate' if risk_score > 40 else 'low'
    }
    
    # Generate insights based on dominant age group
    insights = generate_age_based_insights(dominant_age, risk_score, len(spike_months))
    
    return {
        'location': {'state': state, 'city': city, 'pincode': pincode},
        'temporal_data': temporal_data,
        'risk_metrics': risk_metrics,
        'spike_months': spike_months,
        'insights': insights
    }

def generate_age_based_insights(dominant_age: str, risk_score: int, spike_count: int):
    """Generate insights and recommendations based on dominant age group"""
    insights = {
        'root_causes': [],
        'recommendations': [],
        'priority_actions': []
    }
    
    if dominant_age == '5-17':
        insights['root_causes'] = [
            'School enrollment periods causing spikes',
            'Document requirements for educational institutions',
            'Parental awareness campaigns driving updates'
        ]
        insights['recommendations'] = [
            'Schedule additional staff during school enrollment seasons',
            'Set up mobile units near schools',
            'Implement online appointment system for families'
        ]
    else:
        insights['root_causes'] = [
            'Employment verification requirements',
            'Banking and financial service updates',
            'Government scheme enrollments'
        ]
        insights['recommendations'] = [
            'Extend service hours for working adults',
            'Partner with employers for bulk processing',
            'Implement express lanes for simple updates'
        ]
    
    if risk_score > 70:
        insights['priority_actions'] = [
            'Deploy additional resources immediately',
            'Activate overflow management protocols',
            'Consider temporary service points'
        ]
    elif spike_count > 3:
        insights['priority_actions'] = [
            'Implement predictive scheduling',
            'Develop seasonal staffing plans',
            'Create public awareness campaigns'
        ]
    
    return insights

# Initialize dataset on startup
@app.on_event("startup")
async def startup_event():
    load_dataset()

# Existing endpoints remain unchanged
@app.get("/api/states")
async def get_states():
    """Get list of available states"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    states = sorted(df['state'].unique().tolist())
    return {"states": states}

@app.get("/api/districts/{state}")
async def get_districts(state: str):
    """Get list of districts for a state"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    state_df = df[df['state'] == state]
    if len(state_df) == 0:
        raise HTTPException(status_code=404, detail="State not found")
    
    districts = sorted(state_df['district'].unique().tolist())
    return {"districts": districts}

@app.get("/api/pincodes/{state}/{district}")
async def get_pincodes(state: str, district: str):
    """Get list of pincodes for a district"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    filtered_df = df[(df['state'] == state) & (df['district'] == district)]
    if len(filtered_df) == 0:
        raise HTTPException(status_code=404, detail="District not found")
    
    pincodes = sorted(filtered_df['pincode'].unique().tolist())
    return {"pincodes": pincodes}

@app.get("/api/dates/{state}/{district}/{pincode}")
async def get_dates(state: str, district: str, pincode: str):
    """Get list of available dates for a pincode"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    filtered_df = df[(df['state'] == state) & (df['district'] == district) & (df['pincode'] == pincode)]
    if len(filtered_df) == 0:
        raise HTTPException(status_code=404, detail="Pincode not found")
    
    dates = sorted(filtered_df['date'].dt.strftime('%Y-%m-%d').unique().tolist())
    return {"dates": dates}

@app.post("/api/analyze")
async def analyze_location(location: dict):
    """Analyze location data - POST endpoint for Dashboard"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    try:
        state = location.get('state')
        district = location.get('district')
        pincode = location.get('pincode')
        date = location.get('date')
        
        if not state:
            raise HTTPException(status_code=400, detail="State is required")
        
        if not district:
            raise HTTPException(status_code=400, detail="District is required")
            
        if not pincode:
            raise HTTPException(status_code=400, detail="Pincode is required")
        
        # Filter without date first
        filtered_df = filter_data(state, district, pincode, None)
        
        if len(filtered_df) == 0:
            raise HTTPException(status_code=404, detail=f"No data found for {state}/{district}/{pincode}")
        
        # If date is provided, try to filter by date, but if no data, use all dates
        if date:
            date_filtered = filtered_df[filtered_df['date'].dt.strftime('%Y-%m-%d') == date]
            if len(date_filtered) > 0:
                filtered_df = date_filtered
        
        # Generate graphs
        graphs = generate_graphs(filtered_df, state, district, pincode or 'All')
        
        # Calculate summary
        summary = calculate_summary(filtered_df)
        
        return {
            "location": {
                "state": state,
                "district": district,
                "pincode": pincode,
                "date": date
            },
            "summary": summary,
            "graphs": graphs,
            "total_records": len(filtered_df)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        print(f"Error in analyze_location: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/api/analysis/{state}/{district}/{pincode}")
async def get_analysis(state: str, district: str, pincode: str):
    """Get analysis for specific location"""
    if df is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")
    
    try:
        filtered_df = filter_data(state, district, pincode)
        
        if len(filtered_df) == 0:
            raise HTTPException(status_code=404, detail="No data found for specified location")
        
        # Generate graphs
        graphs = generate_graphs(filtered_df, state, district, pincode)
        
        # Calculate summary
        summary = calculate_summary(filtered_df)
        
        return {
            "location": {
                "state": state,
                "district": district,
                "pincode": pincode
            },
            "summary": summary,
            "graphs": graphs,
            "total_records": len(filtered_df)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/api/graph/{filename}")
async def get_graph(filename: str):
    """Serve generated graph images"""
    file_path = f"{filename}"
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="image/png")
    else:
        raise HTTPException(status_code=404, detail="Graph not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)