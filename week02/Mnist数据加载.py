from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,),(0.3081,))
])
train_dataset=datasets.MNIST(root='./data',train=True,download=True,transform=transform)
test_dataset=datasets.MNIST(root='./data',train=False,download=True,transform=transform)
data_loader=DataLoader(train_dataset,batch_size=32,shuffle=False,num_workers=0)
if __name__ == "__main__":
    for images,labels in data_loader:
        print('MNIST数据加载成功！')
        print(f"图像批次形状:{images.shape}")
        print(f"标签批次形状：{labels.shape}")
        print(f"前5个标签：{labels[0:5]}")
        break
    print(f"\n训练集样本数：{len(train_dataset)}")
    print(f"测试集样本数：{len(test_dataset)}")
    print(f"MNIST类别数:{len(train_dataset.classes)}")