import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE=64

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))
])

train_loader=DataLoader(datasets.CIFAR10("./data",train=True,download=True,transform=transform),
                        batch_size=BATCH_SIZE,shuffle=True)
test_loader=DataLoader(datasets.CIFAR10("./data",train=False,download=True,transform=transform),
                        batch_size=BATCH_SIZE,shuffle=False)

class cifar10(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Sequential(nn.Linear(3072,256),nn.ReLU(),nn.Linear(256,10))
    def forward(self,x):
        return self.fc(x.view(-1,3072))
model=cifar10().to(device)
criterion=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)

for epoch in range(10):
    model.train()
    for data,target in train_loader:
        data,target=data.to(device),target.to(device)
        output=model(data)
        loss=criterion(output,target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    correct=0
    total=0
    with torch.no_grad():
        for data,target in test_loader:
            data,target=data.to(device),target.to(device)
            output=model(data)
            correct+=(output.argmax(1)==target).sum().item()
            total += target.size(0)
        accuracy=(correct/total)*100
        print(f'第{epoch+1}轮准确率是{accuracy:.2f}100%')

