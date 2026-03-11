import pandas as pd
import os
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('TKAgg')
plt.rcParams['font.family']='SimHei'
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
df=pd.read_csv(os.path.join(CURRENT_DIR, '../data/GTSRB_Train.csv'))
# df=pd.read_csv("GTSRB_Train.csv")

print(df.head())
print(df.shape)
df=df.dropna()
invalid=[-1]
df1=df[~df["ClassId"].isin(invalid)]
count=df1["ClassId"].value_counts()
print(count)
# 可视化：柱状图展示类别分布
plt.figure(figsize=(10, 6))  # 加宽图表适配10个类别
plt.bar(
    count.index.astype(str),  # 把数字ID转成字符串，x轴更清晰
    count.values,
    color="#1f77b4"  # 蓝色柱子，美观易读
)

# 给每个柱子加数值标签
for i in range(len(count.values)):
    plt.text(
        i,  # x坐标：第i个柱子
        count.values[i] + 2,  # y坐标：柱子顶部+2（避免贴边）
        str(count.values[i]),  # 显示的数值（转字符串）
        ha="center",  # 水平居中
        fontsize=11
    )

# 优化图表样式
plt.title("GTSRB交通标志数据集类别统计（虚拟）", fontsize=14)
plt.xlabel("交通标志类别ID", fontsize=12)
plt.ylabel("样本数量", fontsize=12)
plt.xticks(rotation=45)  # 旋转标签，避免重叠
plt.grid(axis="y", linestyle="--", alpha=0.7)  # 只显示y轴网格线
plt.tight_layout()  # 自动调整布局，防止标签截断

# 显示图表
plt.show()