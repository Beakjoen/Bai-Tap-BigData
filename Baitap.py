import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules
import warnings
import os

warnings.filterwarnings('ignore')

# ==========================================
# 1. NGUỒN DỮ LIỆU (LOAD DATA)
# ==========================================
file_name = 'HeartDiseaseTrain-Test.csv'

# Kiểm tra xem file có tồn tại không để báo lỗi rõ ràng
if not os.path.exists(file_name):
    print(f"LỖI: Không tìm thấy file '{file_name}'!")
    print(f"Vui lòng copy file '{file_name}' vào cùng thư mục với file code này.")
    print(f"Thư mục hiện tại là: {os.getcwd()}")
    exit()

df = pd.read_csv(file_name)
print(f"Dữ liệu gốc: {df.shape}")
print(df.head())

# ==========================================
# 2. TIỀN XỬ LÝ (PREPROCESSING)
# ==========================================
print("\n--- Đang xử lý dữ liệu ---")

# 2.1. Rời rạc hóa (Binning) các biến liên tục với cut và ngưỡng cụ thể
num_cols = ['age', 'resting_blood_pressure', 'cholestoral', 'Max_heart_rate', 'oldpeak']
df_binned = df.copy()

# Đặt ngưỡng cụ thể cho từng biến (ví dụ)
bin_edges = {
    'age': [0, 40, 55, 65, 100],
    'resting_blood_pressure': [0, 120, 140, 160, 300],
    'cholestoral': [0, 200, 250, 300, 600],
    'Max_heart_rate': [0, 120, 150, 180, 250],
    'oldpeak': [-1, 1, 2, 4, 10]
}
for col in num_cols:
    if col in bin_edges:
        df_binned[col] = pd.cut(df_binned[col], bins=bin_edges[col], labels=[f'{col}_A', f'{col}_B', f'{col}_C', f'{col}_D'])
    else:
        df_binned[col] = pd.cut(df_binned[col], bins=4, labels=[f'{col}_A', f'{col}_B', f'{col}_C', f'{col}_D'])

# 2.2. Mã hóa biến phân loại trực tiếp (không nối tên cột)
cat_cols = [c for c in df.columns if c not in num_cols and c != 'target']
for col in cat_cols:
    df_binned[col] = df_binned[col].astype(str)

# Xử lý cột Target giữ nguyên

# 2.3. Mã hóa One-Hot (Tạo ma trận giao dịch cho Apriori)
X_binary = pd.get_dummies(df_binned, prefix='', prefix_sep='')
print(f"Kích thước ma trận nhị phân sau xử lý: {X_binary.shape}")

# ==========================================
# 3. APRIORI - TÌM LUẬT KẾT HỢP
# ==========================================
print("\n--- Đang chạy Apriori ---")
# Tìm tập phổ biến (Frequent Itemsets) với min_support = 0.25
frequent_itemsets = apriori(X_binary, min_support=0.25, use_colnames=True)

# Sinh luật kết hợp với confidence >= 0.7
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)
rules = rules.sort_values('confidence', ascending=False)

print(f"Số lượng luật tìm thấy: {len(rules)}")
if not rules.empty:
    print("\nTop 5 luật kết hợp (theo Confidence):")
    print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(5))
    # Lưu luật ra file CSV mới
    rules.to_csv('heart_disease_association_rules_v2.csv', index=False)
    print("-> Đã lưu luật vào file 'heart_disease_association_rules_v2.csv'")

# ==========================================
# 4. PHÂN CỤM (K-MEANS) & ĐÁNH GIÁ
# ==========================================
print("\n--- Đang chạy K-Means Clustering ---")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_binary)

ks = range(2, 11)
inertias = []
sils = []

for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(X_scaled, labels))

# Chọn k tối ưu theo Elbow (inertia giảm mạnh nhất)
diffs = np.diff(inertias)
best_k = ks[np.argmin(diffs) + 1]  # +1 vì diff nhỏ nhất là điểm gãy
print(f"Số cụm (k) tối ưu dựa trên Elbow: {best_k}")

# Vẽ biểu đồ Elbow và Silhouette
fig, ax1 = plt.subplots(figsize=(10, 6))

color = 'tab:red'
ax1.set_xlabel('Số lượng cụm (k)')
ax1.set_ylabel('Inertia (SSE)', color=color)
ax1.plot(ks, inertias, marker='o', color=color, label='Inertia')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()  
color = 'tab:blue'
ax2.set_ylabel('Silhouette Score', color=color)  
ax2.plot(ks, sils, marker='s', color=color, label='Silhouette')
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Đánh giá K-Means: Elbow Method và Silhouette Score')
fig.tight_layout()
plt.savefig('clustering_evaluation.png')
print("-> Đã lưu biểu đồ vào file 'clustering_evaluation.png'")
plt.show() 
# ==========================================
# 5. KẾT QUẢ CUỐI CÙNG & SO SÁNH
# ==========================================
# Chạy lại K-Means với k tối ưu
final_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['Cluster_v2'] = final_km.fit_predict(X_scaled)

print("\n--- Thống kê kết quả phân cụm (Cluster_v2) ---")
print(df['Cluster_v2'].value_counts())

# So sánh Cluster_v2 với nhãn Target gốc
print("\n--- Bảng so sánh giữa Cluster_v2 và Bệnh thực tế (Target) ---")
crosstab = pd.crosstab(df['Cluster_v2'], df['target'])
print(crosstab)

df.to_csv('HeartDisease_Clustered_v2.csv', index=False)
print("\n-> Đã lưu dữ liệu phân cụm vào file 'HeartDisease_Clustered_v2.csv'")
print("HOÀN THÀNH!")