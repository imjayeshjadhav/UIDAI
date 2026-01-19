import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from datetime import datetime
import calendar

def generate_state_graphs(df, state_name):
    """Generate all graphs for state-level analysis"""
    graphs = []
    
    # Professional styling
    plt.style.use('default')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 11
    
    # Filter data for state
    state_df = df[df['state'] == state_name].copy()
    
    if len(state_df) == 0:
        return []
    
    # Extract month from date
    state_df['month'] = state_df['date'].dt.month
    state_df['month_name'] = state_df['date'].dt.strftime('%B')
    
    # 1. Timeline Analysis - Monthly Trends
    monthly_data = state_df.groupby('month').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    
    # Age 5-17 Timeline
    plt.figure(figsize=(14, 7))
    plt.plot(monthly_data['month'], monthly_data['bio_age_5_17'], 
             marker='o', linewidth=3, markersize=8, color='#3b82f6', 
             markerfacecolor='white', markeredgewidth=2.5, label='Age 5-17')
    plt.fill_between(monthly_data['month'], monthly_data['bio_age_5_17'], 
                     alpha=0.2, color='#3b82f6')
    
    plt.title(f'{state_name} - Age 5-17 Monthly Trend', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Month', fontsize=13, fontweight='medium')
    plt.ylabel('Biometric Updates', fontsize=13, fontweight='medium')
    plt.xticks(range(1, 13), [calendar.month_abbr[i] for i in range(1, 13)])
    plt.grid(True, alpha=0.2, linestyle='--')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{state_name}_age_5_17_timeline.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'timeline-5-17', 'title': 'Age 5-17 Timeline', 'file': f'{state_name}_age_5_17_timeline.png'})
    
    # Age 17+ Timeline
    plt.figure(figsize=(14, 7))
    plt.plot(monthly_data['month'], monthly_data['bio_age_17_'], 
             marker='o', linewidth=3, markersize=8, color='#8b5cf6', 
             markerfacecolor='white', markeredgewidth=2.5, label='Age 17+')
    plt.fill_between(monthly_data['month'], monthly_data['bio_age_17_'], 
                     alpha=0.2, color='#8b5cf6')
    
    plt.title(f'{state_name} - Age 17+ Monthly Trend', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Month', fontsize=13, fontweight='medium')
    plt.ylabel('Biometric Updates', fontsize=13, fontweight='medium')
    plt.xticks(range(1, 13), [calendar.month_abbr[i] for i in range(1, 13)])
    plt.grid(True, alpha=0.2, linestyle='--')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{state_name}_age_17_plus_timeline.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'timeline-17-plus', 'title': 'Age 17+ Timeline', 'file': f'{state_name}_age_17_plus_timeline.png'})
    
    # 2. Pincode Comparison
    pincode_data = state_df.groupby('pincode').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    pincode_data['total'] = pincode_data['bio_age_5_17'] + pincode_data['bio_age_17_']
    pincode_data = pincode_data.sort_values('total', ascending=False).head(20)
    
    # Classify load levels
    max_load = pincode_data['total'].max()
    pincode_data['load_level'] = pincode_data['total'].apply(
        lambda x: 'high' if x > max_load * 0.7 else 'medium' if x > max_load * 0.4 else 'low'
    )
    
    colors = pincode_data['load_level'].map({'high': '#a84448', 'medium': '#c17817', 'low': '#7d9d8f'})
    
    plt.figure(figsize=(14, 8))
    bars = plt.barh(pincode_data['pincode'], pincode_data['total'], color=colors, alpha=0.8, edgecolor='white', linewidth=1.5)
    
    plt.title(f'{state_name} - Pincode Load Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Total Biometric Updates', fontsize=13, fontweight='medium')
    plt.ylabel('Pincode', fontsize=13, fontweight='medium')
    plt.grid(axis='x', alpha=0.2, linestyle='--')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2, f'{int(width):,}', 
                ha='left', va='center', fontweight='bold', fontsize=9, color='#2d3436')
    
    plt.tight_layout()
    plt.savefig(f'{state_name}_pincode_comparison.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'pincode-comparison', 'title': 'Pincode Load Comparison', 'file': f'{state_name}_pincode_comparison.png'})
    
    # 3. Age Group Dominance by Pincode
    top_pincodes = pincode_data.head(15)
    
    plt.figure(figsize=(14, 8))
    x = np.arange(len(top_pincodes))
    width = 0.35
    
    plt.bar(x - width/2, top_pincodes['bio_age_5_17'], width, label='Age 5-17', 
            color='#3b82f6', alpha=0.8, edgecolor='white', linewidth=1.5)
    plt.bar(x + width/2, top_pincodes['bio_age_17_'], width, label='Age 17+', 
            color='#8b5cf6', alpha=0.8, edgecolor='white', linewidth=1.5)
    
    plt.title(f'{state_name} - Age Group Distribution by Pincode', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Pincode', fontsize=13, fontweight='medium')
    plt.ylabel('Biometric Updates', fontsize=13, fontweight='medium')
    plt.xticks(x, top_pincodes['pincode'], rotation=45, ha='right')
    plt.legend(frameon=False, fontsize=11)
    plt.grid(axis='y', alpha=0.2, linestyle='--')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{state_name}_age_dominance.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'age-dominance', 'title': 'Age Group Dominance', 'file': f'{state_name}_age_dominance.png'})
    
    # 4. District-wise Breakdown
    district_data = state_df.groupby('district').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    district_data['total'] = district_data['bio_age_5_17'] + district_data['bio_age_17_']
    district_data = district_data.sort_values('total', ascending=False).head(15)
    
    plt.figure(figsize=(14, 8))
    bars = plt.barh(district_data['district'], district_data['total'], 
                    color='#546e7a', alpha=0.8, edgecolor='white', linewidth=1.5)
    
    plt.title(f'{state_name} - District Contribution', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Total Biometric Updates', fontsize=13, fontweight='medium')
    plt.ylabel('District', fontsize=13, fontweight='medium')
    plt.grid(axis='x', alpha=0.2, linestyle='--')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    for bar in bars:
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2, f'{int(width):,}', 
                ha='left', va='center', fontweight='bold', fontsize=9, color='#2d3436')
    
    plt.tight_layout()
    plt.savefig(f'{state_name}_district_breakdown.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'district-breakdown', 'title': 'District Breakdown', 'file': f'{state_name}_district_breakdown.png'})
    
    # 5. Combined Timeline (Both Age Groups)
    plt.figure(figsize=(14, 7))
    plt.plot(monthly_data['month'], monthly_data['bio_age_5_17'], 
             marker='o', linewidth=3, markersize=8, color='#3b82f6', 
             markerfacecolor='white', markeredgewidth=2.5, label='Age 5-17')
    plt.plot(monthly_data['month'], monthly_data['bio_age_17_'], 
             marker='s', linewidth=3, markersize=8, color='#8b5cf6', 
             markerfacecolor='white', markeredgewidth=2.5, label='Age 17+')
    
    plt.title(f'{state_name} - Combined Age Group Timeline', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Month', fontsize=13, fontweight='medium')
    plt.ylabel('Biometric Updates', fontsize=13, fontweight='medium')
    plt.xticks(range(1, 13), [calendar.month_abbr[i] for i in range(1, 13)])
    plt.legend(frameon=False, fontsize=11)
    plt.grid(True, alpha=0.2, linestyle='--')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{state_name}_combined_timeline.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    graphs.append({'id': 'combined-timeline', 'title': 'Combined Timeline', 'file': f'{state_name}_combined_timeline.png'})
    
    return graphs

def calculate_state_summary(df, state_name):
    """Calculate summary statistics for state"""
    state_df = df[df['state'] == state_name]
    
    if len(state_df) == 0:
        return None
    
    total_5_17 = state_df['bio_age_5_17'].sum()
    total_17_plus = state_df['bio_age_17_'].sum()
    total_load = total_5_17 + total_17_plus
    
    pincode_count = state_df['pincode'].nunique()
    district_count = state_df['district'].nunique()
    
    # Calculate load classification
    pincode_data = state_df.groupby('pincode').agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    pincode_data['total'] = pincode_data['bio_age_5_17'] + pincode_data['bio_age_17_']
    
    max_load = pincode_data['total'].max()
    high_load = len(pincode_data[pincode_data['total'] > max_load * 0.7])
    medium_load = len(pincode_data[(pincode_data['total'] > max_load * 0.4) & (pincode_data['total'] <= max_load * 0.7)])
    low_load = len(pincode_data[pincode_data['total'] <= max_load * 0.4])
    
    return {
        'total_load': int(total_load),
        'total_5_17': int(total_5_17),
        'total_17_plus': int(total_17_plus),
        'pincode_count': int(pincode_count),
        'district_count': int(district_count),
        'high_load_pincodes': int(high_load),
        'medium_load_pincodes': int(medium_load),
        'low_load_pincodes': int(low_load)
    }
