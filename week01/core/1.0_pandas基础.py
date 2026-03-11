import pandas as pd
df=pd.read_csv('../data/data.csv')
print(df.head())#查看前五行
print(df.shape)#查看数据维度
df=df.dropna()
count=df['class'].value_counts()#统计class列的类别数量
print(count)
df=df.to_csv('results.csv',index=False)