import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# 1. 读取RFM特征数据
rfm = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/rfm_features.csv')
# 选择RFM核心特征进行聚类（Recency、Frequency、Monetary）
cluster_data = rfm[['Recency', 'Frequency', 'Monetary']].copy()

# 2. 数据标准化（消除量纲影响）
scaler = StandardScaler()
cluster_data_scaled = scaler.fit_transform(cluster_data)
cluster_data_scaled = pd.DataFrame(cluster_data_scaled, columns=['Recency_scaled', 'Frequency_scaled', 'Monetary_scaled'])

# 3. 确定K值：轮廓系数法（测试K=3-5）
silhouette_scores = []
k_range = range(3, 6)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(cluster_data_scaled)
    score = silhouette_score(cluster_data_scaled, labels)
    silhouette_scores.append(score)
    print(f"K={k}时轮廓系数：{score:.3f}")

# 选择轮廓系数最大的K（此处以K=3为例，若实际数据K=4更优可调整）
best_k = k_range[np.argmax(silhouette_scores)]
print(f"最优聚类数K={best_k}")

# 4. 执行K-Means聚类
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(cluster_data_scaled)

# 5. 分析聚类结果，定义用户标签
cluster_analysis = rfm.groupby('Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean',
    'CustomerID': 'count'  # 用户数量
}).reset_index()

cluster_analysis.columns = ['聚类编号', '平均最近购买天数', '平均购买次数', '平均消费金额', '用户数量']
cluster_analysis['用户占比(%)'] = (cluster_analysis['用户数量'] / cluster_analysis['用户数量'].sum() * 100).round(2)
print("\n聚类结果分析：")
print(cluster_analysis)

# 定义用户标签（以K=3为例）
def define_user_label(row):
    if row['平均最近购买天数'] < 10 and row['平均购买次数'] > 100 and row['平均消费金额'] > 50000:
        return '顶级核心用户'
    elif row['平均最近购买天数'] < 20 and row['平均购买次数'] > 40 and row['平均消费金额'] > 15000:
        return '高端忠诚用户'
    elif row['平均最近购买天数'] < 30 and row['平均购买次数'] > 20 and row['平均消费金额'] > 10000:
        return '高价值活跃用户'
    elif row['平均最近购买天数'] < 60 and row['平均购买次数'] > 2 and row['平均消费金额'] > 300:
        return '中价值稳定用户'
    else:
        return '低价值沉睡用户'

cluster_analysis['用户标签'] = cluster_analysis.apply(define_user_label, axis=1)
print("\n用户分群标签定义：")
print(cluster_analysis[['聚类编号', '用户标签', '用户数量', '用户占比(%)']])

# 6. 可视化：RFM三维散点图
plt.rcParams['font.sans-serif'] = ['SimHei']
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 颜色映射
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3']
labels = cluster_analysis['用户标签'].tolist()

for i in range(best_k):
    cluster_data = rfm[rfm['Cluster'] == i]
    ax.scatter(
        cluster_data['Recency'],
        cluster_data['Frequency'],
        cluster_data['Monetary'],
        c=colors[i],  # 现在i最大为4，colors[4]存在
        label=labels[i],
        s=50,
        alpha=0.7
    )

ax.set_xlabel('Recency（最近购买天数）', fontsize=12)
ax.set_ylabel('Frequency（购买次数）', fontsize=12)
ax.set_zlabel('Monetary（消费金额，元）', fontsize=12)
ax.set_title(f'图2-2 RFM用户分群三维散点图（K={best_k}）', fontsize=14)
ax.legend()
plt.tight_layout()
plt.savefig('D:/数据挖掘代码/DataMiningFinalProject/visualization/rfm_3d_scatter.png', dpi=300)
print("\nRFM三维散点图已保存至 visualization/rfm_3d_scatter.png")

# 7. 保存聚类结果
rfm_with_label = pd.merge(rfm, cluster_analysis[['聚类编号', '用户标签']], left_on='Cluster', right_on='聚类编号', how='inner')
rfm_with_label = rfm_with_label.drop('聚类编号', axis=1)
rfm_with_label.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/user_clusters.csv', index=False, encoding='utf-8')
cluster_analysis.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/cluster_analysis.csv', index=False, encoding='utf-8')