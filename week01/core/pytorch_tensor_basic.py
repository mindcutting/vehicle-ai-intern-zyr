#PyTorch 张量练习
import torch
# 创建指定数值的张量
x = torch.tensor([1, 2, 3])  # 从列表创建1维张量
y = torch.tensor([[1, 2], [3, 4]])  # 从列表创建2维张量
# 创建特殊张量
z1 = torch.zeros((2, 3))  # 全0张量，形状(2,3)
z2 = torch.ones((3, 3))   # 全1张量，形状(3,3)
z3 = torch.eye(3)         # 单位矩阵（对角线为1）
z4 = torch.rand((2, 3))   # 0-1均匀分布的随机张量
z5 = torch.randn((2, 3))  # 标准正态分布的随机张量
z6 = torch.arange(0, 10, 2)  # 从0到10（不包含），步长2：[0,2,4,6,8]
print(x)
print(y)
print(z1)
print(z2)
print(z3)
print(z4)
print(z5)
print(z6)
#从NumPy数组转换
import numpy as np
np_arr = np.array([1,2,3])
tensor_from_np = torch.from_numpy(np_arr)
print(tensor_from_np)
z = torch.tensor([[1,2,3],[4,5,6]])
print("张量形状：", z.shape)  # 输出 torch.Size([2, 3])
print("张量维度：", z.ndim)   # 输出 2
print("数据类型：", z.dtype)  # 输出 torch.int64（默认整数类型）
print("设备（CPU/GPU）：", z.device)  # 输出 cpu（默认）