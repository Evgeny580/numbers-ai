import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.utils import logits_to_probs
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

class Torch1(nn.Module()):
    def __init__(self):
        super(Torch1, self).__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10))
        
    def forward(self, x):
        x = self.flatten()
        logits = self.linear_relu_stack(x)
        return logits

def training(epoches=5, batch_size=64, learning_rate = 0.01):
    device = torch.device("cpu")
    print(Torch1())
    train_dataset = MNIST(root='./data', train=True, download=True, transform=ToTensor())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataset = MNIST(root='./data', train=False, download=True, transform=ToTensor())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model = Torch1().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters, lr = learning_rate)
    for epoches in range(epoches):
        model.train()
        total_loss = 0
        for batch, (X, y) in enumerate(train_loader):
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if batch % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs} | Batch {batch}/{len(train_loader)} | Loss: {loss.item():.4f}")
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad:
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                _, predicted = torch.max(pred, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        accuracy = correct/total
        print(accuracy, epoches)
    return model, device

model, device = train_mnist_model(batch_size=64, epochs=5, learning_rate=0.1)

