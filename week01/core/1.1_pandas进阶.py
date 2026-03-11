import pandas as pd
import os
col_names= [
    "class", "truncated", "occluded", "alpha",
    "xmin", "ymin", "xmax", "ymax",
    "height", "width", "length", "x", "y", "z", "rotation_y"
]
all_data=[]
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
label_folder = os.path.join(CURRENT_DIR, '../data/kitti_labels')
# label_folder=r'D:\Python\pythonProject1\pythonProject1\twilight1\practice\KITTI_sim\training\label_2'

for filename in os.listdir(label_folder):
    if filename.endswith('.txt'):
        file_path=os.path.join(label_folder,filename)
        df_single=pd.read_csv(
            file_path,
            sep=("\s+"),
            header=None,
            names=col_names
        )
        df_single["filename"]=filename
        all_data.append(df_single)
df_kitti=pd.concat(all_data,ignore_index=True)
df_clean=df_kitti.dropna()
invalid_classes=["DontCare","Misc"]
df_filtered=df_clean[~df_clean['class'].isin(invalid_classes)]

# 读取单个txt文件（适配相对路径）
df=pd.read_csv(os.path.join(label_folder, '000000.txt'),
               sep='\s+',
               header=None,
               names=col_names)

print(df.head())#查看前五行
print(df.shape)#查看数据维度
df=df.dropna()
count=df_filtered['class'].value_counts()#统计class列的类别数量
count_sorted=count.sort_values(ascending=True)#按数量排列
print(count_sorted)

df_filtered.to_csv(os.path.join(CURRENT_DIR, '../data/results.csv'),index=False)