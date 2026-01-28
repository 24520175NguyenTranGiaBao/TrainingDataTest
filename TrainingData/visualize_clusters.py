"""
Visualize Cluster Centroids - Daily Load Profiles
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. ĐỌC VÀ CHUẨN BỊ DỮ LIỆU
# =============================================================================
print("Đang đọc dữ liệu...")
df = pd.read_csv('archive/smart_city_energy_dataset.csv')
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df['DateStr'] = df['Timestamp'].dt.strftime('%Y-%m-%d')

# Tạo daily features
daily_features = df.groupby('DateStr').agg({
    'Electricity Load': list,
    'Is Weekend': 'first',
    'Is Holiday': 'first',
    'Season': 'first',
    'Temperature (°C)': 'mean',
    'Weather Condition': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unknown',
    'Hour of Day': 'count'
}).reset_index()

daily_features.columns = ['DateStr', 'Load_Profile', 'Is_Weekend', 'Is_Holiday', 
                          'Season', 'Temp_Mean', 'Weather', 'Num_Points']
daily_features = daily_features[daily_features['Num_Points'] == 48].copy()

# Chuẩn bị profile matrix
profile_matrix = np.array(daily_features['Load_Profile'].tolist())
profile_normalized = (profile_matrix - profile_matrix.mean(axis=1, keepdims=True)) / \
                     (profile_matrix.std(axis=1, keepdims=True) + 1e-8)

# K-Means với K=5
additional_features = daily_features[['Is_Weekend', 'Is_Holiday', 'Season', 'Temp_Mean']].copy()
additional_features['Season'] = additional_features['Season'].astype(float)
additional_features = StandardScaler().fit_transform(additional_features)
combined_features = np.hstack([profile_normalized, additional_features * 2])

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
daily_features['Cluster'] = kmeans.fit_predict(combined_features)

# =============================================================================
# 2. TÍNH CENTROIDS THỰC TẾ (LOAD TRUNG BÌNH MỖI CỤM)
# =============================================================================
print("Đang tính centroids...")

# Tính centroid cho từng cluster
cluster_centroids = {}
cluster_stats = {}

for cluster_id in range(5):
    cluster_mask = daily_features['Cluster'] == cluster_id
    cluster_profiles = profile_matrix[cluster_mask]
    
    # Centroid = mean profile
    centroid = cluster_profiles.mean(axis=0)
    std = cluster_profiles.std(axis=0)
    
    cluster_centroids[cluster_id] = {
        'mean': centroid,
        'std': std,
        'count': cluster_mask.sum()
    }
    
    # Stats
    cluster_data = daily_features[cluster_mask]
    cluster_stats[cluster_id] = {
        'weekend_pct': cluster_data['Is_Weekend'].mean() * 100,
        'holiday_pct': cluster_data['Is_Holiday'].mean() * 100,
        'season_mode': cluster_data['Season'].mode().iloc[0],
        'temp_mean': cluster_data['Temp_Mean'].mean()
    }

# Tạo labels cho clusters
season_names = {0: 'Đông', 1: 'Xuân', 2: 'Hè', 3: 'Thu'}
cluster_labels = {}

for cid, stats in cluster_stats.items():
    parts = []
    if stats['holiday_pct'] > 30:
        parts.append('Ngày lễ')
    if stats['weekend_pct'] > 60:
        parts.append('Cuối tuần')
    parts.append(f"Mùa {season_names[stats['season_mode']]}")
    cluster_labels[cid] = ' - '.join(parts)

# =============================================================================
# 3. VISUALIZATION
# =============================================================================
print("Đang tạo visualization...")

# Tạo time labels (30 phút intervals)
time_labels = [f"{h:02d}:{m:02d}" for h in range(24) for m in [0, 30]]

# Color palette
colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

# Figure 1: All centroids on one plot
fig1, ax1 = plt.subplots(figsize=(14, 6))

for cid in range(5):
    centroid = cluster_centroids[cid]['mean']
    count = cluster_centroids[cid]['count']
    label = f"{cluster_labels[cid]} ({count} ngày)"
    ax1.plot(centroid, color=colors[cid], linewidth=2.5, label=label, alpha=0.9)

ax1.set_xlabel('Thời gian trong ngày', fontsize=12)
ax1.set_ylabel('Electricity Load (kW)', fontsize=12)
ax1.set_title('CLUSTER CENTROIDS - Daily Load Profiles', fontsize=14, fontweight='bold')
ax1.set_xticks(range(0, 48, 4))
ax1.set_xticklabels([time_labels[i] for i in range(0, 48, 4)], rotation=45)
ax1.legend(loc='upper left', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 47)

plt.tight_layout()
plt.savefig('cluster_centroids_combined.png', dpi=150, bbox_inches='tight')
print("✓ Đã lưu: cluster_centroids_combined.png")

# Figure 2: Individual subplots with confidence bands
fig2, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for cid in range(5):
    ax = axes[cid]
    centroid = cluster_centroids[cid]['mean']
    std = cluster_centroids[cid]['std']
    count = cluster_centroids[cid]['count']
    stats = cluster_stats[cid]
    
    # Plot mean with confidence band
    x = np.arange(48)
    ax.fill_between(x, centroid - std, centroid + std, color=colors[cid], alpha=0.2)
    ax.plot(centroid, color=colors[cid], linewidth=2.5)
    
    # Title and labels
    ax.set_title(f'Cluster {cid}: {cluster_labels[cid]}\n({count} ngày)', 
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Giờ')
    ax.set_ylabel('Load (kW)')
    ax.set_xticks(range(0, 48, 8))
    ax.set_xticklabels(['00:00', '04:00', '08:00', '12:00', '16:00', '20:00'])
    ax.grid(True, alpha=0.3)
    
    # Stats text box
    stats_text = f"Weekend: {stats['weekend_pct']:.0f}%\nHoliday: {stats['holiday_pct']:.0f}%\nTemp: {stats['temp_mean']:.1f}°C"
    ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Hide the 6th subplot
axes[5].axis('off')

plt.suptitle('REGIME CLUSTERING - Individual Cluster Profiles', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('cluster_centroids_individual.png', dpi=150, bbox_inches='tight')
print("✓ Đã lưu: cluster_centroids_individual.png")

# Figure 3: Normalized profiles comparison
fig3, ax3 = plt.subplots(figsize=(14, 6))

for cid in range(5):
    centroid = cluster_centroids[cid]['mean']
    # Normalize to 0-1 range
    centroid_norm = (centroid - centroid.min()) / (centroid.max() - centroid.min())
    label = f"Cluster {cid}: {cluster_labels[cid]}"
    ax3.plot(centroid_norm, color=colors[cid], linewidth=2.5, label=label, alpha=0.9)

ax3.set_xlabel('Thời gian trong ngày', fontsize=12)
ax3.set_ylabel('Normalized Load (0-1)', fontsize=12)
ax3.set_title('NORMALIZED DAILY PROFILES - So sánh hình dáng tiêu thụ điện', fontsize=14, fontweight='bold')
ax3.set_xticks(range(0, 48, 4))
ax3.set_xticklabels([time_labels[i] for i in range(0, 48, 4)], rotation=45)
ax3.legend(loc='upper left', fontsize=10)
ax3.grid(True, alpha=0.3)
ax3.set_xlim(0, 47)

plt.tight_layout()
plt.savefig('cluster_centroids_normalized.png', dpi=150, bbox_inches='tight')
print("✓ Đã lưu: cluster_centroids_normalized.png")

# Figure 4: Heatmap comparison
fig4, ax4 = plt.subplots(figsize=(14, 5))

# Create heatmap data
heatmap_data = np.array([cluster_centroids[cid]['mean'] for cid in range(5)])
heatmap_labels = [f"C{cid}: {cluster_labels[cid][:25]}..." for cid in range(5)]

im = ax4.imshow(heatmap_data, aspect='auto', cmap='YlOrRd')
ax4.set_yticks(range(5))
ax4.set_yticklabels(heatmap_labels)
ax4.set_xticks(range(0, 48, 4))
ax4.set_xticklabels([time_labels[i] for i in range(0, 48, 4)], rotation=45)
ax4.set_xlabel('Thời gian trong ngày', fontsize=12)
ax4.set_title('HEATMAP - Load Patterns theo Cluster', fontsize=14, fontweight='bold')

cbar = plt.colorbar(im, ax=ax4)
cbar.set_label('Load (kW)')

plt.tight_layout()
plt.savefig('cluster_heatmap.png', dpi=150, bbox_inches='tight')
print("✓ Đã lưu: cluster_heatmap.png")

# =============================================================================
# 4. RULE-BASED REGIME VISUALIZATION
# =============================================================================
print("\nĐang tạo visualization cho Rule-Based Regimes...")

def assign_regime(row):
    if row['Is_Holiday'] == 1:
        return 'Holiday'
    if row['Is_Weekend'] == 1:
        return 'Weekend_Summer' if row['Season'] == 2 else 'Weekend_Other'
    if row['Weather'] in ['rainy', 'snowy']:
        return 'Extreme_Weather'
    if row['Season'] == 2:
        return 'Summer_Hot' if row['Temp_Mean'] > 35 else 'Summer_Normal'
    elif row['Season'] == 0:
        return 'Winter'
    return 'Weekday_Transition'

daily_features['Regime'] = daily_features.apply(assign_regime, axis=1)

# Calculate centroids for rule-based regimes
regime_colors = {
    'Holiday': '#e74c3c',
    'Weekend_Summer': '#f39c12', 
    'Weekend_Other': '#f1c40f',
    'Summer_Normal': '#2ecc71',
    'Summer_Hot': '#e67e22',
    'Winter': '#3498db',
    'Weekday_Transition': '#9b59b6',
    'Extreme_Weather': '#1abc9c'
}

fig5, ax5 = plt.subplots(figsize=(14, 7))

for regime in daily_features['Regime'].unique():
    mask = daily_features['Regime'] == regime
    regime_profiles = profile_matrix[mask]
    centroid = regime_profiles.mean(axis=0)
    count = mask.sum()
    color = regime_colors.get(regime, '#95a5a6')
    ax5.plot(centroid, color=color, linewidth=2.5, label=f"{regime} ({count} ngày)", alpha=0.9)

ax5.set_xlabel('Thời gian trong ngày', fontsize=12)
ax5.set_ylabel('Electricity Load (kW)', fontsize=12)
ax5.set_title('RULE-BASED REGIMES - Daily Load Profiles', fontsize=14, fontweight='bold')
ax5.set_xticks(range(0, 48, 4))
ax5.set_xticklabels([time_labels[i] for i in range(0, 48, 4)], rotation=45)
ax5.legend(loc='upper left', fontsize=10, ncol=2)
ax5.grid(True, alpha=0.3)
ax5.set_xlim(0, 47)

plt.tight_layout()
plt.savefig('regime_profiles_rule_based.png', dpi=150, bbox_inches='tight')
print("✓ Đã lưu: regime_profiles_rule_based.png")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("VISUALIZATION HOÀN THÀNH!")
print("=" * 60)
print("""
Các file đã tạo:
1. cluster_centroids_combined.png   - Tất cả centroids trên 1 biểu đồ
2. cluster_centroids_individual.png - Từng cluster riêng biệt với confidence band
3. cluster_centroids_normalized.png - So sánh hình dáng (normalized 0-1)
4. cluster_heatmap.png              - Heatmap load theo giờ
5. regime_profiles_rule_based.png   - Profiles theo Rule-Based regimes
""")

plt.show()
