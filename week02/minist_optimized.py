import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch

#Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE=64
LEARNING_RATE=0.0005
#Data Loading
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,),(0.3081,))
])
train_dataset = datasets.MNIST('./data',train=True,download=False,transform=transform)
train_loader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
#model
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(784, 128),
            nn.BatchNorm1d(128),  # BN层：稳定分布（线性层后+激活前）
            nn.ReLU(),
            nn.Dropout(0.3), #Dropout：丢弃50%神经元（激活后）
            nn.Linear(128, 10),
        )
    def forward(self, x):
        return self.fc(x.view(-1,784))
#初始化核心组件
model= MNISTNet().to(DEVICE)
criterion = nn.CrossEntropyLoss() #分类损失
optimizer = optim.Adam(model.parameters(),lr=LEARNING_RATE) #优化器
#训练循环
model.train()
for epoch in range(3):
    for batch_idx, (data,target) in enumerate(train_loader):
        data, target = data.to(DEVICE),target.to(DEVICE)

        output = model(data) #前向传播
        loss = criterion(output,target) #计算损失
        optimizer.zero_grad()#清空梯度
        loss.backward() #反向传播
        optimizer.step() #优化更新

        #简单打印进度
        if batch_idx %10 == 0:
            print(f"轮{epoch+1}批{batch_idx}损失：{loss.item():.4f}")
print("训练完成！")
