"""
Regime Clustering for Energy Load Forecasting - Version 2
Phân cụm theo nhiều tiêu chí như report.md mô tả:
- Daily Profile Vector
- Weekend/Holiday
- Season
- Weather Condition
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. ĐỌC VÀ TIỀN XỬ LÝ DỮ LIỆU
# =============================================================================
print("=" * 70)
print("REGIME CLUSTERING - SMART CITY ENERGY DATASET")
print("=" * 70)

df = pd.read_csv('archive/smart_city_energy_dataset.csv')
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df['DateStr'] = df['Timestamp'].dt.strftime('%Y-%m-%d')

print(f"✓ Đã đọc: {len(df):,} dòng")
print(f"✓ Khoảng thời gian: {df['Timestamp'].min()} → {df['Timestamp'].max()}")

# =============================================================================
# 2. TẠO DAILY FEATURES
# =============================================================================
print("\n" + "-" * 70)
print("TẠO DAILY FEATURES")
print("-" * 70)

# Tính các đặc trưng cho mỗi ngày
daily_features = df.groupby('DateStr').agg({
    'Electricity Load': ['mean', 'max', 'min', 'std', list],
    'Is Weekend': 'first',
    'Is Holiday': 'first',
    'Season': 'first',
    'Temperature (°C)': 'mean',
    'Weather Condition': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unknown',
    'Hour of Day': 'count'  # Để kiểm tra số điểm dữ liệu
}).reset_index()

# Flatten column names
daily_features.columns = ['DateStr', 'Load_Mean', 'Load_Max', 'Load_Min', 'Load_Std', 
                          'Load_Profile', 'Is_Weekend', 'Is_Holiday', 'Season',
                          'Temp_Mean', 'Weather', 'Num_Points']

# Lọc ngày đủ 48 điểm (30 phút x 48 = 24 giờ)
daily_features = daily_features[daily_features['Num_Points'] == 48].copy()
print(f"✓ Số ngày đủ dữ liệu: {len(daily_features)}")

# =============================================================================
# 3. PHƯƠNG PHÁP 1: PHÂN CỤM THEO RULE-BASED (Dễ giải thích)
# =============================================================================
print("\n" + "=" * 70)
print("PHƯƠNG PHÁP 1: RULE-BASED CLUSTERING")
print("=" * 70)

def assign_regime_rule_based(row):
    """Phân cụm theo quy tắc logic như report.md mô tả"""
    
    # Ưu tiên 1: Ngày lễ
    if row['Is_Holiday'] == 1:
        return 'Holiday'
    
    # Ưu tiên 2: Cuối tuần
    if row['Is_Weekend'] == 1:
        if row['Season'] == 2:  # Mùa hè
            return 'Weekend_Summer'
        else:
            return 'Weekend_Other'
    
    # Ưu tiên 3: Sự kiện thời tiết cực đoan
    if row['Weather'] == 'rainy' or row['Weather'] == 'snowy':
        return 'Extreme_Weather'
    
    # Ưu tiên 4: Theo mùa
    if row['Season'] == 2:  # Mùa hè (Season=2)
        if row['Temp_Mean'] > 35:
            return 'Summer_HotDay'
        else:
            return 'Summer_Normal'
    elif row['Season'] == 0:  # Mùa đông (Season=0)
        return 'Winter'
    else:
        return 'Weekday_Transition'  # Xuân/Thu

daily_features['Regime_RuleBased'] = daily_features.apply(assign_regime_rule_based, axis=1)

print("\nPhân bố các regime (Rule-Based):")
print(daily_features['Regime_RuleBased'].value_counts())

# =============================================================================
# 4. PHƯƠNG PHÁP 2: DAILY PROFILE VECTOR + K-MEANS
# =============================================================================
print("\n" + "=" * 70)
print("PHƯƠNG PHÁP 2: DAILY PROFILE VECTOR + K-MEANS")
print("=" * 70)

# Chuẩn bị profile matrix
profile_matrix = np.array(daily_features['Load_Profile'].tolist())

# Chuẩn hóa từng ngày (để so sánh hình dáng, không phải magnitude)
profile_normalized = (profile_matrix - profile_matrix.mean(axis=1, keepdims=True)) / \
                     (profile_matrix.std(axis=1, keepdims=True) + 1e-8)

# Kết hợp với các features khác
additional_features = daily_features[['Is_Weekend', 'Is_Holiday', 'Season', 'Temp_Mean']].copy()
additional_features['Season'] = additional_features['Season'].astype(float)
additional_features = StandardScaler().fit_transform(additional_features)

# Kết hợp profile + features
combined_features = np.hstack([profile_normalized, additional_features * 2])  # Weight features

# Tìm K tối ưu
print("\nTìm số cụm tối ưu:")
results = []
for k in range(4, 9):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(combined_features)
    sil = silhouette_score(combined_features, labels)
    results.append((k, sil))
    print(f"  K={k}: Silhouette = {sil:.4f}")

optimal_k = max(results, key=lambda x: x[1])[0]
print(f"\n✓ Số cụm tối ưu: {optimal_k}")

# Fit final model
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
daily_features['Cluster_KMeans'] = kmeans_final.fit_predict(combined_features)

# =============================================================================
# 5. PHÂN TÍCH VÀ ĐÁNH NHÃN CÁC CỤM K-MEANS
# =============================================================================
print("\n" + "=" * 70)
print("PHÂN TÍCH CÁC CỤM K-MEANS")
print("=" * 70)

cluster_analysis = daily_features.groupby('Cluster_KMeans').agg({
    'Is_Weekend': 'mean',
    'Is_Holiday': 'mean',
    'Season': lambda x: x.mode().iloc[0],
    'Temp_Mean': 'mean',
    'Weather': lambda x: x.mode().iloc[0],
    'Load_Mean': 'mean',
    'DateStr': 'count'
}).rename(columns={'DateStr': 'Num_Days'})

print("\n" + cluster_analysis.to_string())

# Tự động đặt tên cho các cụm dựa trên đặc điểm
def auto_label_cluster(row):
    labels = []
    if row['Is_Holiday'] > 0.3:
        labels.append('Holiday')
    if row['Is_Weekend'] > 0.6:
        labels.append('Weekend')
    if row['Season'] == 2:
        labels.append('Summer')
    elif row['Season'] == 0:
        labels.append('Winter')
    if row['Temp_Mean'] > 30:
        labels.append('Hot')
    elif row['Temp_Mean'] < 15:
        labels.append('Cold')
    return '_'.join(labels) if labels else f'Cluster_{row.name}'

cluster_analysis['Label'] = cluster_analysis.apply(auto_label_cluster, axis=1)
print("\n\nNhãn tự động cho các cụm:")
for idx, row in cluster_analysis.iterrows():
    print(f"  Cụm {idx}: {row['Label']} ({row['Num_Days']} ngày)")

# Map labels về daily_features
label_map = cluster_analysis['Label'].to_dict()
daily_features['Regime_KMeans'] = daily_features['Cluster_KMeans'].map(label_map)

# =============================================================================
# 6. LƯU KẾT QUẢ
# =============================================================================
print("\n" + "=" * 70)
print("LƯU KẾT QUẢ")
print("=" * 70)

# Merge về dataframe gốc
df_result = df.merge(
    daily_features[['DateStr', 'Regime_RuleBased', 'Regime_KMeans', 'Cluster_KMeans']], 
    on='DateStr', 
    how='left'
)

# Lưu file chính
df_result.to_csv('smart_city_with_regimes.csv', index=False)
print(f"✓ Đã lưu: smart_city_with_regimes.csv ({len(df_result):,} dòng)")

# Tạo thư mục và tách file theo từng regime
os.makedirs('regimes_rule_based', exist_ok=True)
os.makedirs('regimes_kmeans', exist_ok=True)

print("\nTách file theo Rule-Based Regime:")
for regime in daily_features['Regime_RuleBased'].unique():
    regime_df = df_result[df_result['Regime_RuleBased'] == regime]
    filename = f"regimes_rule_based/{regime.replace(' ', '_')}.csv"
    regime_df.to_csv(filename, index=False)
    print(f"  {regime}: {len(regime_df):,} dòng")

print("\nTách file theo K-Means Regime:")
for regime in daily_features['Regime_KMeans'].unique():
    regime_df = df_result[df_result['Regime_KMeans'] == regime]
    safe_name = str(regime).replace(' ', '_').replace('/', '_')
    filename = f"regimes_kmeans/{safe_name}.csv"
    regime_df.to_csv(filename, index=False)
    print(f"  {regime}: {len(regime_df):,} dòng")

# =============================================================================
# 7. TẠO BÁO CÁO TỔNG HỢP
# =============================================================================
print("\n" + "=" * 70)
print("BÁO CÁO TỔNG HỢP")
print("=" * 70)

summary = f"""
REGIME CLUSTERING SUMMARY
=========================

Dataset: smart_city_energy_dataset.csv
Số dòng gốc: {len(df):,}
Số ngày đủ dữ liệu: {len(daily_features)}

PHƯƠNG PHÁP 1: RULE-BASED
-------------------------
Phân cụm theo logic:
{daily_features['Regime_RuleBased'].value_counts().to_string()}

PHƯƠNG PHÁP 2: K-MEANS (K={optimal_k})
--------------------------------------
Phân cụm theo Daily Profile + Features:
{daily_features['Regime_KMeans'].value_counts().to_string()}

FILES ĐÃ TẠO:
- smart_city_with_regimes.csv (file chính với labels)
- regimes_rule_based/*.csv (tách theo Rule-Based)
- regimes_kmeans/*.csv (tách theo K-Means)
"""

print(summary)

with open('regime_clustering_report.txt', 'w', encoding='utf-8') as f:
    f.write(summary)
print("✓ Đã lưu báo cáo: regime_clustering_report.txt")

print("\n" + "=" * 70)
print("HOÀN THÀNH!")
print("=" * 70)
