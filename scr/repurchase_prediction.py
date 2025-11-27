import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 1. 读取清洗后数据，构建复购标签
df = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/cleaned_data.csv')
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# 定义划分时间：以数据集中最后30天为预测窗口，之前为特征窗口
last_date = df['InvoiceDate'].max()
prediction_window = timedelta(days=30)
feature_window_end = last_date - prediction_window

# 构建用户标签：30天内有购买则为1（复购），否则为0
user_repurchase = df[df['InvoiceDate'] > feature_window_end]['CustomerID'].unique()
all_users = df['CustomerID'].unique()

repurchase_label = pd.DataFrame({
    'CustomerID': all_users,
    'Repurchase': [1 if user in user_repurchase else 0 for user in all_users]
})

# 2. 构建特征集（RFM+购买时段+商品偏好）
# 读取RFM特征
rfm = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/rfm_features.csv')
# 读取用户聚类结果
user_clusters = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/user_clusters.csv')[['CustomerID', '用户标签']]

# 合并特征
features = pd.merge(rfm, user_clusters, on='CustomerID', how='inner')
features = pd.merge(features, repurchase_label, on='CustomerID', how='inner')

# 处理分类特征（用户标签）：独热编码
features = pd.get_dummies(features, columns=['用户标签'], drop_first=True)

# 选择最终特征（排除非特征列）
feature_cols = [col for col in features.columns if col not in ['CustomerID', 'Repurchase', 'TotalOrders', 'MorningOrders', 'NightOrders']]
X = features[feature_cols]
y = features['Repurchase']

# 3. 数据划分（训练集70%，测试集30%）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 数据标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"训练集样本数：{len(X_train)}，复购用户占比：{y_train.mean():.3f}")
print(f"测试集样本数：{len(X_test)}，复购用户占比：{y_test.mean():.3f}")



#模型训练与评估
# 1. 定义3种模型并训练
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
}

# 存储模型性能
model_performance = []

for name, model in models.items():
    # 训练模型
    model.fit(X_train_scaled, y_train)

    # 预测
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    # 计算F1分数
    train_f1 = f1_score(y_train, y_train_pred)
    test_f1 = f1_score(y_test, y_test_pred)

    model_performance.append({
        'Model': name,
        'Train F1': train_f1,
        'Test F1': test_f1
    })

    print(f"\n{name} 模型性能：")
    print(f"训练集F1：{train_f1:.3f}")
    print(f"测试集F1：{test_f1:.3f}")
    print("测试集分类报告：")
    print(classification_report(y_test, y_test_pred))

    # 混淆矩阵可视化
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['未复购', '复购'],
                yticklabels=['未复购', '复购'])
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.title(f'图3-1 {name}测试集混淆矩阵', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'D:/数据挖掘代码/DataMiningFinalProject/visualization/{name.replace(" ", "_")}_confusion_matrix.png', dpi=300)

# 2. 选择最优模型（以F1分数最高的Random Forest为例）
performance_df = pd.DataFrame(model_performance)
best_model_name = performance_df.sort_values('Test F1', ascending=False).iloc[0]['Model']
best_model = models[best_model_name]
print(
    f"\n最优模型：{best_model_name}，测试集F1：{performance_df[performance_df['Model'] == best_model_name]['Test F1'].iloc[0]:.3f}")

# 3. 特征重要性分析
if best_model_name == 'Random Forest':
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=feature_importance.head(10))
    plt.xlabel('特征重要性', fontsize=12)
    plt.ylabel('特征名称', fontsize=12)
    plt.title('图3-2 复购预测Top10特征重要性（Random Forest）', fontsize=14)
    plt.tight_layout()
    plt.savefig('D:/数据挖掘代码/DataMiningFinalProject/visualization/feature_importance.png', dpi=300)

    print("\nTop10特征重要性：")
    print(feature_importance.head(10).round(3))

# 新增：当最优模型为Decision Tree时，计算并保存特征重要性
elif best_model_name == 'Decision Tree':
    # 计算Decision Tree的特征重要性（与Random Forest API一致）
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,  # 特征名称（与训练时一致）
        'Importance': best_model.feature_importances_  # Decision Tree的特征重要性属性
    }).sort_values('Importance', ascending=False)  # 按重要性降序排序

    # 可视化特征重要性条形图（格式与Random Forest一致，仅修改标题）
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=feature_importance.head(10))  # 取Top10特征
    plt.xlabel('特征重要性（Gini系数）', fontsize=12)  # 补充说明重要性计算方式
    plt.ylabel('特征名称', fontsize=12)
    plt.title('图3-2 复购预测Top10特征重要性（Decision Tree）', fontsize=14)  # 标题适配模型
    plt.tight_layout()  # 自动调整布局，避免标签截断
    plt.savefig('D:/数据挖掘代码/DataMiningFinalProject/visualization/feature_importance.png', dpi=300)

    # 打印Top10特征重要性，便于业务解读
    print("\nTop10特征重要性（Decision Tree）：")
    print(feature_importance.head(10).round(3))

# 4. 保存预测结果
# 对所有用户进行预测
X_all_scaled = scaler.transform(X)
features['Predicted_Repurchase'] = best_model.predict(X_all_scaled)
features['Predicted_Probability'] = best_model.predict_proba(X_all_scaled)[:, 1]  # 复购概率

# 保存结果
prediction_result = features[['CustomerID', 'Repurchase', 'Predicted_Repurchase', 'Predicted_Probability']]
prediction_result.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/prediction_results.csv', index=False, encoding='utf-8')
print("\n预测结果已保存至 data/processed/prediction_results.csv")


#营销策略制定
# 1. 读取用户分群和预测结果
user_clusters = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/user_clusters.csv')[['CustomerID', '用户标签']]
prediction_result = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/prediction_results.csv')

# 合并数据：用户分群+复购预测
user_strategy = pd.merge(user_clusters, prediction_result, on='CustomerID', how='inner')

# 2. 分析各分群复购情况
strategy_analysis = user_strategy.groupby('用户标签').agg({
    'CustomerID': 'count',
    'Repurchase': 'mean',  # 实际复购率
    'Predicted_Repurchase': 'mean'  # 预测复购率
}).reset_index()

strategy_analysis.columns = ['用户标签', '用户数量', '实际复购率', '预测复购率']
strategy_analysis['复购风险等级'] = strategy_analysis['预测复购率'].apply(
    lambda x: '低风险' if x > 0.6 else '中风险' if x > 0.3 else '高风险'
)

print("\n各用户分群复购情况分析：")
print(strategy_analysis.round(3))

# 3. 制定营销策略表
marketing_strategy = pd.DataFrame({
    '用户标签': strategy_analysis['用户标签'],
    '复购风险等级': strategy_analysis['复购风险等级'],
    '用户特征': [
        '最近购买时间近、购买频次高、消费金额中等',  # 中价值稳定用户
        '最近购买时间远、购买频次低、消费金额小',  # 低价值沉睡用户
        '最近购买时间极近、购买频次极高、消费金额超大',  # 顶级核心用户
        '最近购买时间近、购买频次高、消费金额大',  # 高价值活跃用户
        '最近购买时间极近、购买频次高、消费金额超大'  # 高端忠诚用户
    ],
    '推荐营销策略': [
        '1. 定期推送个性化商品；2. 满减优惠券（如满200减50）；3. 消费达标赠礼品',  # 中价值稳定用户
        '1. 唤醒折扣券（如8折）；2. 专属活动短信提醒；3. 低价引流商品推荐',  # 低价值沉睡用户
        '1. 私人定制服务；2. 限量款优先购；3. 终身会员权益+专属客户经理',  # 顶级核心用户
        '1. 会员专属权益（积分加倍、专属客服）；2. 新品优先体验；3. 高价值商品组合推荐',  # 高价值活跃用户
        '1. 高端会员俱乐部准入；2. 定制化礼盒赠送；3. 消费返现（返现比例5%）'  # 高端忠诚用户
    ],
    '执行周期': ['每月1次', '每2周1次', '长期维护+季度回访', '长期维护', '长期维护+月度回访']
})

print("\n分群营销策略表：")
print(marketing_strategy.to_string(index=False))

# 4. 保存营销策略
marketing_strategy.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/marketing_strategy.csv', index=False, encoding='utf-8')
print("\n营销策略表已保存至 data/processed/marketing_strategy.csv")