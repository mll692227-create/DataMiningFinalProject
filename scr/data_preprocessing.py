import pandas as pd
import numpy as np
from datetime import datetime

# 1. 读取原始数据
df = pd.read_excel(r'D:\数据挖掘代码\DataMiningFinalProject\data\raw\Online Retail.xlsx', engine='openpyxl')

# 2. 缺失值处理：删除CustomerID缺失记录
print(f"清洗前数据行数：{len(df)}")
df = df.dropna(subset=['CustomerID'])  # 删除CustomerID缺失行
print(f"删除缺失值后行数：{len(df)}")

# 3. 异常值处理：删除负数量、0单价订单
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
print(f"删除异常值后行数：{len(df)}")

# 4. 时间格式转换
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# 5. 保存清洗后数据
df.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/cleaned_data.csv', index=False, encoding='utf-8')
print("清洗后数据已保存至 data/processed/cleaned_data.csv")

# 6. 输出预处理后数据集描述
print("\n预处理后数据集关键统计量：")
print(df.describe().round(2))
print(f"\n数据时间范围：{df['InvoiceDate'].min()} 至 {df['InvoiceDate'].max()}")
print(f"涉及国家数量：{df['Country'].nunique()}")
print(f"用户数量：{df['CustomerID'].nunique()}")
print(f"商品数量：{df['StockCode'].nunique()}")


#构造用户级特征
# 1. 读取清洗后数据
df = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/cleaned_data.csv')
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# 2. 定义RFM计算基准时间（取数据集中最后一天+1天）
reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

# 3. 计算RFM指标
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency：最近购买天数
    'InvoiceNo': 'nunique',  # Frequency：购买次数（按订单编号去重）
    'Quantity': 'sum'  # 先计算总购买数量，后续结合单价算消费金额
}).reset_index()

# 重命名列名
rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'TotalQuantity']

# 计算Monetary（总消费金额=数量×单价）
df['Amount'] = df['Quantity'] * df['UnitPrice']
monetary = df.groupby('CustomerID')['Amount'].sum().reset_index()
monetary.columns = ['CustomerID', 'Monetary']

# 合并RFM指标
rfm = pd.merge(rfm, monetary, on='CustomerID', how='inner')

# 4. 构造购买时段偏好（晨间：6-12点，夜间：18-24点）
df['Hour'] = df['InvoiceDate'].dt.hour
morning_orders = df[df['Hour'].between(6, 12)].groupby('CustomerID')['InvoiceNo'].nunique().reset_index()
morning_orders.columns = ['CustomerID', 'MorningOrders']
night_orders = df[df['Hour'].between(18, 23)].groupby('CustomerID')['InvoiceNo'].nunique().reset_index()
night_orders.columns = ['CustomerID', 'NightOrders']

# 计算时段占比（若用户无订单则为0）
user_orders = df.groupby('CustomerID')['InvoiceNo'].nunique().reset_index()
user_orders.columns = ['CustomerID', 'TotalOrders']

rfm = pd.merge(rfm, user_orders, on='CustomerID', how='inner')
rfm = pd.merge(rfm, morning_orders, on='CustomerID', how='left').fillna(0)
rfm = pd.merge(rfm, night_orders, on='CustomerID', how='left').fillna(0)

rfm['MorningRatio'] = (rfm['MorningOrders'] / rfm['TotalOrders']).round(3)
rfm['NightRatio'] = (rfm['NightOrders'] / rfm['TotalOrders']).round(3)

# 5. 保存RFM特征数据
rfm.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/rfm_features.csv', index=False, encoding='utf-8')
print("RFM特征数据已保存至 data/processed/rfm_features.csv")
print("\nRFM特征统计：")
print(rfm[['Recency', 'Frequency', 'Monetary', 'MorningRatio', 'NightRatio']].describe().round(3))



#构造商品级特征
# 1. 读取清洗后数据
df = pd.read_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/cleaned_data.csv')

# 2. 计算商品被购买频次（被多少个订单购买）
product_freq = df.groupby('StockCode')['InvoiceNo'].nunique().reset_index()
product_freq.columns = ['StockCode', 'PurchaseFrequency']

# 3. 计算商品平均订单量（总购买数量/订单数）
product_quantity = df.groupby('StockCode').agg({
    'Quantity': 'sum',
    'InvoiceNo': 'nunique'
}).reset_index()
product_quantity['AvgOrderQuantity'] = (product_quantity['Quantity'] / product_quantity['InvoiceNo']).round(2)
product_quantity = product_quantity[['StockCode', 'AvgOrderQuantity']]

# 4. 合并商品特征（添加商品描述）
product_features = pd.merge(
    df[['StockCode', 'Description']].drop_duplicates(),  # 去重获取商品描述
    product_freq,
    on='StockCode',
    how='inner'
)
product_features = pd.merge(product_features, product_quantity, on='StockCode', how='inner')

# 5. 保存商品特征数据
product_features.to_csv('D:/数据挖掘代码/DataMiningFinalProject/data/processed/product_features.csv', index=False, encoding='utf-8')
print("商品特征数据已保存至 data/processed/product_features.csv")
print(f"\n商品特征统计：")
print(f"商品总数：{len(product_features)}")
print(f"平均购买频次：{product_features['PurchaseFrequency'].mean():.2f}")
print(f"平均订单量：{product_features['AvgOrderQuantity'].mean():.2f}")
