# 📚 TÀI LIỆU MÔ TẢ DỰ ÁN REGIME CLUSTERING
## Phân cụm bối cảnh cho dự báo điện năng tiêu thụ

---

## 📋 Mục lục
1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Mô tả chi tiết từng file](#3-mô-tả-chi-tiết-từng-file)
4. [Quy trình thực hiện](#4-quy-trình-thực-hiện)
5. [Kết quả đạt được](#5-kết-quả-đạt-được)
6. [Hướng dẫn sử dụng](#6-hướng-dẫn-sử-dụng)

---

## 1. Tổng quan dự án

### 1.1. Mục tiêu
Phân cụm dữ liệu tiêu thụ điện theo các **bối cảnh (regimes)** khác nhau để phục vụ cho việc huấn luyện mô hình **Meta-learning (MAML)** trong dự báo điện năng.

### 1.2. Phương pháp phân cụm
Dự án triển khai **2 phương pháp** phân cụm song song:

| Phương pháp | Mô tả | Số regimes |
|-------------|-------|------------|
| **Rule-Based** | Phân cụm theo logic nghiệp vụ (ngày lễ, cuối tuần, mùa...) | 6 regimes |
| **K-Means Daily Profile** | Phân cụm theo hình dáng biểu đồ phụ tải 24h | 4-5 clusters |

### 1.3. Dataset
- **Tên:** Smart City Energy Dataset
- **Nguồn:** `archive/smart_city_energy_dataset.csv`
- **Kích thước:** 72,960 dòng (1,520 ngày × 48 điểm đo/ngày)
- **Tần suất:** 30 phút/lần đo

---

## 2. Cấu trúc thư mục

```
D:\TrainingData\
│
├── 📁 archive/                         # Dữ liệu gốc
│   └── smart_city_energy_dataset.csv   # Dataset chính (72,960 dòng)
│
├── 📁 regimes_rule_based/              # Output: Phân cụm Rule-Based
│   ├── Holiday.csv                     # Ngày lễ (2,016 dòng)
│   ├── Summer_Normal.csv               # Mùa hè thường (20,976 dòng)
│   ├── Weekday_Transition.csv          # Ngày thường Xuân/Thu (17,424 dòng)
│   ├── Weekend_Other.csv               # Cuối tuần không phải mùa hè (12,336 dòng)
│   ├── Weekend_Summer.csv              # Cuối tuần mùa hè (7,872 dòng)
│   └── Winter.csv                      # Mùa đông (12,336 dòng)
│
├── 📁 regimes_kmeans/                  # Output: Phân cụm K-Means
│   ├── Holiday_Summer.csv              # Cluster ngày lễ mùa hè (2,016 dòng)
│   ├── Summer.csv                      # Cluster mùa hè (33,648 dòng)
│   ├── Weekend_Summer.csv              # Cluster cuối tuần mùa hè (20,064 dòng)
│   └── Winter.csv                      # Cluster mùa đông (17,232 dòng)
│
├── 📄 regime_clustering_v2.py          # Script chính - phân cụm
├── 📄 visualize_clusters.py            # Script visualization
├── 📄 smart_city_with_regimes.csv      # Dữ liệu đã gắn nhãn regime
├── 📄 cluster_centroids.csv            # Dữ liệu centroid các cluster
├── 📄 regime_clustering_report.txt     # Báo cáo kết quả phân cụm
│
├── 📊 cluster_centroids_combined.png   # Biểu đồ: Tất cả centroids
├── 📊 cluster_centroids_individual.png # Biểu đồ: Từng cluster riêng
├── 📊 cluster_centroids_normalized.png # Biểu đồ: So sánh hình dáng
├── 📊 cluster_heatmap.png              # Biểu đồ: Heatmap
├── 📊 regime_profiles_rule_based.png   # Biểu đồ: Profiles Rule-Based
│
├── 📄 report.md                        # Đề cương nghiên cứu
├── 📄 report.pdf                       # Bản PDF đề cương
└── 📄 DOCUMENTATION.md                 # File tài liệu này
```

---

## 3. Mô tả chi tiết từng file

### 3.1. 📁 Thư mục `archive/`

#### `smart_city_energy_dataset.csv`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Dataset gốc chứa dữ liệu tiêu thụ điện của thành phố thông minh |
| **Số dòng** | 72,960 |
| **Thời gian** | 1,520 ngày (khoảng 4 năm) |
| **Tần suất** | 30 phút/lần (48 điểm đo/ngày) |

**Các cột dữ liệu:**
| Tên cột | Mô tả | Kiểu dữ liệu |
|---------|-------|--------------|
| `Timestamp` | Thời điểm đo | datetime |
| `Electricity Load` | Công suất tiêu thụ (kW) | float |
| `Temperature (°C)` | Nhiệt độ | float |
| `Humidity (%)` | Độ ẩm | float |
| `Hour of Day` | Giờ trong ngày (0-23) | int |
| `Day of Week` | Ngày trong tuần (0-6) | int |
| `Is Weekend` | Có phải cuối tuần (0/1) | int |
| `Is Holiday` | Có phải ngày lễ (0/1) | int |
| `Season` | Mùa (0=Đông, 1=Xuân, 2=Hè, 3=Thu) | int |
| `Weather Condition` | Điều kiện thời tiết | string |

---

### 3.2. 📄 Scripts Python

#### `regime_clustering_v2.py`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Script chính thực hiện phân cụm dữ liệu |
| **Input** | `archive/smart_city_energy_dataset.csv` |
| **Output** | `smart_city_with_regimes.csv`, `regimes_rule_based/`, `regimes_kmeans/` |

**Chức năng chính:**

1. **Đọc và tiền xử lý dữ liệu**
   - Đọc file CSV gốc
   - Chuyển đổi Timestamp sang datetime
   - Lọc các ngày đủ 48 điểm dữ liệu

2. **Tạo Daily Features**
   - `Load_Profile`: Vector 48 chiều (phụ tải mỗi 30 phút)
   - `Load_Mean`, `Load_Max`, `Load_Min`, `Load_Std`: Thống kê phụ tải
   - `Is_Weekend`, `Is_Holiday`, `Season`, `Temp_Mean`, `Weather`

3. **Phân cụm Rule-Based**
   ```
   Ưu tiên 1: Ngày lễ → Holiday
   Ưu tiên 2: Cuối tuần → Weekend_Summer hoặc Weekend_Other
   Ưu tiên 3: Thời tiết cực đoan → Extreme_Weather
   Ưu tiên 4: Theo mùa → Summer_Normal, Summer_HotDay, Winter, Weekday_Transition
   ```

4. **Phân cụm K-Means**
   - Chuẩn hóa Daily Profile (48 chiều)
   - Kết hợp với features bổ sung (Weekend, Holiday, Season, Temp)
   - Tìm K tối ưu (4-8) bằng Silhouette Score
   - Tự động đặt tên cluster dựa trên đặc điểm

5. **Xuất kết quả**
   - Lưu file chính với labels
   - Tách file theo từng regime

---

#### `visualize_clusters.py`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Script tạo các biểu đồ visualization cho clusters |
| **Input** | `archive/smart_city_energy_dataset.csv` |
| **Output** | 5 file PNG visualization |

**Chức năng chính:**

1. **Tính Centroid** cho từng cluster
   - Mean profile (hình dáng trung bình)
   - Standard deviation (độ lệch chuẩn)

2. **Tính Cluster Statistics**
   - % ngày cuối tuần
   - % ngày lễ
   - Nhiệt độ trung bình
   - Mùa phổ biến nhất

3. **Tạo Visualization**
   - Combined plot: Tất cả centroids trên 1 biểu đồ
   - Individual plots: Từng cluster với confidence band
   - Normalized plot: So sánh hình dáng (scale 0-1)
   - Heatmap: Load patterns theo giờ
   - Rule-based profiles: Centroids theo phân cụm logic

---

### 3.3. 📄 Output Files

#### `smart_city_with_regimes.csv`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | File dữ liệu chính đã được gắn nhãn regime |
| **Số dòng** | 72,960 |
| **Kích thước** | ~60 MB |

**Các cột MỚI được thêm vào:**
| Tên cột | Mô tả |
|---------|-------|
| `DateStr` | Ngày (YYYY-MM-DD) |
| `Regime_RuleBased` | Nhãn regime theo phương pháp Rule-Based |
| `Regime_KMeans` | Nhãn regime theo phương pháp K-Means |
| `Cluster_KMeans` | Số thứ tự cluster K-Means (0, 1, 2...) |

**Cách sử dụng:**
```python
import pandas as pd
df = pd.read_csv('smart_city_with_regimes.csv')

# Lọc theo regime Rule-Based
holiday_data = df[df['Regime_RuleBased'] == 'Holiday']

# Lọc theo regime K-Means
summer_data = df[df['Regime_KMeans'] == 'Summer']
```

---

#### `cluster_centroids.csv`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Chứa giá trị centroid (trung tâm) của mỗi cluster |
| **Số dòng** | 4-5 (tùy số cluster) |
| **Số cột** | 49 (48 giá trị load + 1 cột Cluster ID) |

**Cấu trúc:**
| Cột | Mô tả |
|-----|-------|
| `Hour_0` đến `Hour_47` | Giá trị load trung bình tại mỗi thời điểm 30 phút |
| `Cluster` | ID của cluster |

---

#### `regime_clustering_report.txt`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Báo cáo tóm tắt kết quả phân cụm |
| **Nội dung** | Thống kê số ngày mỗi regime, danh sách files đã tạo |

---

### 3.4. 📁 Thư mục `regimes_rule_based/`

Chứa dữ liệu đã tách theo phương pháp **Rule-Based**:

| File | Mô tả | Số ngày | Số dòng | Tỷ lệ |
|------|-------|---------|---------|-------|
| `Holiday.csv` | Ngày lễ (tất cả các mùa) | 42 | 2,016 | 2.8% |
| `Weekend_Summer.csv` | Cuối tuần trong mùa hè | 164 | 7,872 | 10.8% |
| `Weekend_Other.csv` | Cuối tuần không phải mùa hè | 257 | 12,336 | 16.9% |
| `Summer_Normal.csv` | Ngày thường mùa hè | 437 | 20,976 | 28.8% |
| `Winter.csv` | Ngày mùa đông | 257 | 12,336 | 16.9% |
| `Weekday_Transition.csv` | Ngày thường mùa Xuân/Thu | 363 | 17,424 | 23.9% |
| **TỔNG** | | **1,520** | **72,960** | **100%** |

**Logic phân cụm:**
```
IF Is_Holiday = 1 → Holiday
ELSE IF Is_Weekend = 1:
    IF Season = 2 (Hè) → Weekend_Summer
    ELSE → Weekend_Other
ELSE IF Season = 2 (Hè) → Summer_Normal
ELSE IF Season = 0 (Đông) → Winter
ELSE → Weekday_Transition
```

---

### 3.5. 📁 Thư mục `regimes_kmeans/`

Chứa dữ liệu đã tách theo phương pháp **K-Means**:

| File | Mô tả | Số ngày | Số dòng | Tỷ lệ |
|------|-------|---------|---------|-------|
| `Summer.csv` | Cluster mùa hè chung | 701 | 33,648 | 46.1% |
| `Weekend_Summer.csv` | Cluster cuối tuần mùa hè | 418 | 20,064 | 27.5% |
| `Winter.csv` | Cluster mùa đông | 359 | 17,232 | 23.6% |
| `Holiday_Summer.csv` | Cluster ngày lễ mùa hè | 42 | 2,016 | 2.8% |
| **TỔNG** | | **1,520** | **72,960** | **100%** |

**Đặc điểm từng cluster:**
- **Summer**: Phụ tải cao vào buổi trưa-chiều (sử dụng điều hòa)
- **Weekend_Summer**: Pattern cuối tuần với peak buổi sáng muộn
- **Winter**: Phụ tải cao buổi sáng và tối (sưởi ấm, chiếu sáng)
- **Holiday_Summer**: Pattern nghỉ ngơi, phụ tải thấp và dàn trải

---

### 3.6. 📊 Files Visualization

#### `cluster_centroids_combined.png`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Biểu đồ tổng hợp tất cả cluster centroids |
| **Trục X** | Thời gian trong ngày (00:00 - 23:30) |
| **Trục Y** | Electricity Load (kW) |
| **Ý nghĩa** | So sánh hình dáng tiêu thụ điện giữa các cluster |

---

#### `cluster_centroids_individual.png`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Biểu đồ riêng cho từng cluster với confidence band |
| **Nội dung** | 5 subplot, mỗi subplot là 1 cluster |
| **Thông tin hiển thị** | Mean profile, ±1 std, % weekend, % holiday, temp mean |

---

#### `cluster_centroids_normalized.png`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | So sánh hình dáng (shape) của các cluster |
| **Trục Y** | Normalized Load (0-1) |
| **Ý nghĩa** | Loại bỏ yếu tố magnitude, chỉ so sánh pattern |

---

#### `cluster_heatmap.png`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Heatmap hiển thị load patterns theo giờ |
| **Trục X** | Thời gian trong ngày |
| **Trục Y** | Cluster ID |
| **Màu sắc** | Đậm = Load cao, nhạt = Load thấp |

---

#### `regime_profiles_rule_based.png`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Biểu đồ profiles cho phân cụm Rule-Based |
| **Nội dung** | Centroid của 6 regimes theo logic |

---

### 3.7. 📄 Documentation Files

#### `report.md` và `report.pdf`
| Thuộc tính | Giá trị |
|------------|---------|
| **Mô tả** | Đề cương nghiên cứu gốc |
| **Nội dung** | Research gap, câu hỏi nghiên cứu, pipeline, phương pháp |

---

## 4. Quy trình thực hiện

### 4.1. Flowchart tổng quan

```
┌─────────────────────────────────────────────────────────────────┐
│                     INPUT: Dataset gốc                          │
│              archive/smart_city_energy_dataset.csv              │
│                      (72,960 dòng)                              │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                  TIỀN XỬ LÝ DỮ LIỆU                             │
│  • Chuyển đổi Timestamp                                         │
│  • Lọc ngày đủ 48 điểm dữ liệu                                  │
│  • Tạo Daily Features (1,520 ngày)                              │
└─────────────────────────┬───────────────────────────────────────┘
                          │
            ┌─────────────┴─────────────┐
            ▼                           ▼
┌───────────────────────┐   ┌───────────────────────┐
│   RULE-BASED          │   │   K-MEANS             │
│   CLUSTERING          │   │   CLUSTERING          │
│                       │   │                       │
│ • Logic nghiệp vụ     │   │ • Daily Profile 48D   │
│ • 6 regimes           │   │ • Silhouette Score    │
│                       │   │ • 4-5 clusters        │
└───────────┬───────────┘   └───────────┬───────────┘
            │                           │
            ▼                           ▼
┌───────────────────────┐   ┌───────────────────────┐
│ regimes_rule_based/   │   │ regimes_kmeans/       │
│ • Holiday.csv         │   │ • Summer.csv          │
│ • Summer_Normal.csv   │   │ • Weekend_Summer.csv  │
│ • Winter.csv          │   │ • Winter.csv          │
│ • Weekend_*.csv       │   │ • Holiday_Summer.csv  │
│ • Weekday_Trans...csv │   │                       │
└───────────────────────┘   └───────────────────────┘
            │                           │
            └─────────────┬─────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    VISUALIZATION                                │
│              visualize_clusters.py                              │
│                                                                 │
│  Output: 5 file PNG (centroids, heatmap, profiles...)          │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2. Các bước chạy code

**Bước 1:** Chạy script phân cụm
```bash
python regime_clustering_v2.py
```

**Bước 2:** Chạy script visualization
```bash
python visualize_clusters.py
```

---

## 5. Kết quả đạt được

### 5.1. Thống kê phân cụm

#### Rule-Based (6 regimes)
| Regime | Số ngày | Tỷ lệ | Đặc điểm |
|--------|---------|-------|----------|
| Summer_Normal | 437 | 28.8% | Ngày thường mùa hè, phụ tải cao |
| Weekday_Transition | 363 | 23.9% | Ngày thường Xuân/Thu |
| Weekend_Other | 257 | 16.9% | Cuối tuần không phải mùa hè |
| Winter | 257 | 16.9% | Mùa đông, sưởi ấm |
| Weekend_Summer | 164 | 10.8% | Cuối tuần mùa hè |
| Holiday | 42 | 2.8% | Ngày lễ |

#### K-Means (4 clusters)
| Cluster | Số ngày | Tỷ lệ | Đặc điểm |
|---------|---------|-------|----------|
| Summer | 701 | 46.1% | Pattern mùa hè chung |
| Weekend_Summer | 418 | 27.5% | Pattern cuối tuần mùa hè |
| Winter | 359 | 23.6% | Pattern mùa đông |
| Holiday_Summer | 42 | 2.8% | Pattern ngày lễ mùa hè |

### 5.2. Đánh giá chất lượng

| Metric | Giá trị |
|--------|---------|
| Số cụm K-Means tối ưu | K = 5 |
| Silhouette Score | Được tính tự động |
| Tổng dữ liệu được phân cụm | 100% (72,960 dòng) |

---

## 6. Hướng dẫn sử dụng

### 6.1. Đọc dữ liệu đã phân cụm

```python
import pandas as pd

# Đọc file chính với tất cả labels
df = pd.read_csv('smart_city_with_regimes.csv')

# Lọc theo regime Rule-Based
winter_data = df[df['Regime_RuleBased'] == 'Winter']
holiday_data = df[df['Regime_RuleBased'] == 'Holiday']

# Lọc theo regime K-Means
summer_cluster = df[df['Regime_KMeans'] == 'Summer']
```

### 6.2. Đọc file riêng theo regime

```python
# Đọc trực tiếp file regime đã tách
holiday = pd.read_csv('regimes_rule_based/Holiday.csv')
summer_kmeans = pd.read_csv('regimes_kmeans/Summer.csv')
```

### 6.3. Sử dụng cho Meta-learning Task Construction

```python
# Tạo task cho MAML theo từng regime
import os

# Lấy danh sách tất cả regimes
rule_based_regimes = os.listdir('regimes_rule_based')
kmeans_regimes = os.listdir('regimes_kmeans')

# Mỗi file regime sẽ là một "task" cho Meta-learning
for regime_file in rule_based_regimes:
    task_data = pd.read_csv(f'regimes_rule_based/{regime_file}')
    # Xử lý task_data cho MAML training...
```

---

## 📝 Ghi chú

### Mapping với Pipeline nghiên cứu (report.md)

| Bước Pipeline | File thực hiện | Trạng thái |
|---------------|----------------|------------|
| Preprocessing | `regime_clustering_v2.py` | ✅ Hoàn thành |
| Regime Clustering | `regime_clustering_v2.py` | ✅ Hoàn thành |
| XAI Tầng 1 (Giải thích cụm) | `visualize_clusters.py` | ✅ Hoàn thành |
| Task Construction | Cần phát triển | ⏳ Chờ triển khai |
| Meta-learning (MAML) | Cần phát triển | ⏳ Chờ triển khai |
| Few-shot Evaluation | Cần phát triển | ⏳ Chờ triển khai |
| XAI Tầng 2 (SHAP/LIME) | Cần phát triển | ⏳ Chờ triển khai |

---

**Ngày tạo tài liệu:** 28/01/2026  
**Phiên bản:** 1.0  
**Tác giả:** [Nhóm nghiên cứu]

