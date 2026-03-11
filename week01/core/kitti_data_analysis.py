import pandas as pd
import os
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("TKAgg")
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

col_names = [
    "class", "truncated", "occluded", "alpha",
    "xmin", "ymin", "xmax", "ymax",
    "height", "width", "length", "x", "y", "z", "rotation_y"
]

all_data = []
# 路径配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
label_folder = os.path.join(CURRENT_DIR, '../data/kitti_labels')
# label_folder = r'D:\Python\pythonProject1\pythonProject1\twilight1\practice\KITTI_sim\training\label_2'

for f in os.listdir(label_folder):
    if f.endswith('.txt'):
        file_path = os.path.join(label_folder, f)
        df_single = pd.read_csv(
            file_path,
            sep="\s+",
            header=None,
            names=col_names
        )
        df_single['filename'] = f
        all_data.append(df_single)

df_total = pd.concat(all_data, ignore_index=True)
df_clean = df_total.dropna()
invalid = ['DontCare', 'Misc']
df_filtered = df_clean[~df_clean["class"].isin(invalid)]

count = df_filtered["class"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(count.index, count.values)
for i in range(len(count.values)):
    plt.text(
        i,
        count.values[i]+0.05,
        str(count.values[i]),
        ha='center',
        fontsize=12
    )
plt.title("KITTI数据集目标类别统计")
plt.xlabel("目标类别")
plt.xticks(rotation=30)
plt.ylabel("数量")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()