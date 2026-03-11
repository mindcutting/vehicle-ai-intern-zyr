import matplotlib.pyplot as plt
import pandas as pd
import os
import matplotlib

matplotlib.use("TKAgg")
plt.rcParams['font.family']='SimHei'
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
df=pd.read_csv(os.path.join(CURRENT_DIR, '../data/data.csv'))
print(df.head())#查看前五行
print(df.shape)#查看数据维度
df=df.dropna()
count=df['class'].value_counts()#统计class列的类别数量
print(count)
df.to_csv(os.path.join(CURRENT_DIR, '../data/results.csv'),index=False)
plt.figure(figsize=(8,5))
numbers=count.values
plt.bar(count.index,count.values)
for i in range(len(numbers)):
    plt.text(i,numbers[i]+0.1,str(numbers[i]),ha='center',fontsize=10) #ha=horizontal alignment
plt.title("KITTI数据集目标类别统计")
plt.xlabel("目标类别")
plt.xticks(rotation=30)#旋转45度，避免类别名挤在一起
plt.ylabel("数量")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()#自动调整布局：避免标题 / 标签被截断
plt.show()