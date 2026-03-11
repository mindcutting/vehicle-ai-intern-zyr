#核心：通用数据分析类封装
import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib
matplotlib.use("TKAgg")
plt.rcParams['font.family']='SimHei'
# DataAnalyzer类
class DataAnalyzer:
    # 初始化
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
    # 数据加载 + 清洗
    def load_and_clean(self, invalid_classes):
        self.df = pd.read_csv(self.data_path)
        self.df = self.df.dropna()
        # 过滤无效类别
        self.df = self.df[~self.df["ClassId"].isin(invalid_classes)]

    # 统计类别数量
    def count_classes(self):
        count = self.df["ClassId"].value_counts()
        print("类别统计：")
        print(count)
        return count

    # 可视化
    def visualize(self, count):
        plt.rcParams['font.family'] = 'SimHei'
        plt.figure(figsize=(10, 6))
        plt.bar(count.index.astype(str), count.values)

        # 加数值标签
        for i in range(len(count.values)):
            plt.text(i, count.values[i]+2, str(count.values[i]), ha='center')

        plt.title("类别分布统计")
        plt.xlabel("类别ID")
        plt.ylabel("数量")
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--')
        plt.tight_layout()
        plt.show()
# 核心调用逻辑
if __name__ == "__main__":
    # 1. 配置参数（根据你的数据集改）
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(CURRENT_DIR, '../data/GTSRB_Train.csv')
    INVALID_CLASSES = [-1]
    # 2. 创建类的实例（对象）
    analyzer = DataAnalyzer(data_path=DATA_PATH)
    # 3. 调用加载+清洗方法（传入无效类别列表）
    analyzer.load_and_clean(invalid_classes=INVALID_CLASSES)
    # 4. 调用统计方法（接收返回的统计结果）
    count_result = analyzer.count_classes()
    # 5. 调用可视化方法（传入统计结果）
    analyzer.visualize(count=count_result)