import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from data import get_mnist_dataloaders
from model import MNISTNet

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
train_loader,test_loader=get_mnist_dataloaders(batch_size=64)
model=MNISTNet().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer= optim.Adam(model.parameters(),lr=0.001)
writer=SummaryWriter(f'runs/mnist_light_{torch.__version__}')

for epoch in range(3):
    model.train()
    train_loss=0.0
    for batch_idx, (data,target) in enumerate(train_loader):
        data, target = data.to(DEVICE),target.to(DEVICE)

        output = model(data) #前向传播
        loss = criterion(output,target) #计算损失
        optimizer.zero_grad()#清空梯度
        loss.backward() #反向传播
        optimizer.step() #优化更新
        train_loss+=loss.item()
        if batch_idx % 10 == 0:
            print(f"轮{epoch + 1}批{batch_idx}损失：{loss.item():.4f}")
    avg_train_loss=train_loss/len(train_loader)
    writer.add_scalar('Loss/Train',avg_train_loss,epoch)
    # 简单打印进度


    model.eval()
    val_loss=0.0
    correct=0
    total=0
    with torch.no_grad():
        for data, target in test_loader:
            data,target = data.to(DEVICE),target.to(DEVICE)
            output = model(data)
            val_loss += criterion(output,target).item()
            correct +=output.argmax(1).eq(target).sum().item()
            total+= target.size(0)
        val_acc = 100. * correct / total
        writer.add_scalar('Accuracy/Validation', val_acc, epoch)  # 记录准确率
        print(f"轮{epoch + 1}验证准确率：{val_acc:.2f}%\n")


writer.close()
print("训练完成！")
