import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 数据准备：将每个订单转换为商品集合
df = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/cleaned_data.csv')

# 过滤高频商品（减少计算量，可选）
product_freq = df.groupby('StockCode')['InvoiceNo'].nunique().reset_index()
high_freq_products = product_freq[product_freq['InvoiceNo'] >= 5]['StockCode'].tolist()
df_filtered = df[df['StockCode'].isin(high_freq_products)]

# 按订单分组，获取商品列表
transactions = df_filtered.groupby('InvoiceNo')['Description'].apply(list).tolist()

# 2. 转换为One-Hot编码
te = TransactionEncoder()
te_array = te.fit_transform(transactions)
transaction_df = pd.DataFrame(te_array, columns=te.columns_)

# 3. Apriori算法挖掘频繁项集（最小支持度=0.01）
frequent_itemsets = apriori(transaction_df, min_support=0.01, use_colnames=True)
print(f"频繁项集数量：{len(frequent_itemsets)}")
print("\n前10个频繁项集：")
print(frequent_itemsets.head(10).sort_values('support', ascending=False))

# 4. 生成关联规则（最小置信度可调整，默认0.1）
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.1)
# 按提升度排序，取前5条强关联规则
top_rules = rules.sort_values('lift', ascending=False).head(5)
print("\n前5条强关联规则：")
print(top_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].round(3))

# 5. 可视化：频繁项集热力图（选取支持度前10的商品）
top_10_products = frequent_itemsets[frequent_itemsets['itemsets'].apply(len) == 1].sort_values('support', ascending=False).head(10)
top_10_names = [list(item)[0] for item in top_10_products['itemsets']]

# 筛选包含Top10商品的2项频繁项集
two_item_sets = frequent_itemsets[frequent_itemsets['itemsets'].apply(len) == 2]
two_item_filtered = []
for idx, row in two_item_sets.iterrows():
    items = list(row['itemsets'])
    if items[0] in top_10_names and items[1] in top_10_names:
        two_item_filtered.append({
            'item1': items[0],
            'item2': items[1],
            'support': row['support']
        })

if two_item_filtered:
    two_item_df = pd.DataFrame(two_item_filtered)
    # 构建热力图矩阵
    heatmap_data = two_item_df.pivot(index='item1', columns='item2', values='support').fillna(0)
    # 补全对称矩阵
    heatmap_data = heatmap_data + heatmap_data.T
    np.fill_diagonal(heatmap_data.values, top_10_products.set_index('itemsets')['support'].values)

    # 绘制热力图
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.figure(figsize=(12, 10))
    sns.heatmap(heatmap_data, annot=True, cmap='YlOrRd', fmt='.3f', cbar_kws={'label': '支持度'})
    plt.title('图2-1 高频商品频繁项集热力图', fontsize=14)
    plt.xlabel('商品名称', fontsize=12)
    plt.ylabel('商品名称', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('D:/数据挖掘代码/DataMiningFinalProject/visualization/association_heatmap.png', dpi=300)
    print("\n关联规则热力图已保存至 visualization/association_heatmap.png")

# 6. 保存关联规则结果
rules.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/association_rules.csv', index=False, encoding='utf-8')