import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleCNN
from data import get_trainloader
from pathlib import Path

train_loader = get_trainloader(batch_size = 64)
model = SimpleCNN()
criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)
num_epochs, start_epoch = 30, 0

checkpoint_path = Path("checkpoint.pth")

if checkpoint_path.is_file():
  checkpoint = torch.load('checkpoint.pth')
  model.load_state_dict(checkpoint['model_state_dict'])
  optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
  start_epoch = checkpoint['epoch'] + 1

for epoch in range(start_epoch, num_epochs):
  correct, total_loss, count = 0, 0.0, 0
  for images, labels in train_loader:
    outputs = model(images)
    loss = criterion(outputs, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    value, predicted = torch.max(outputs, 1)
    correct += (predicted == labels).sum().item()
    total_loss += loss.item()
    count += labels.size(0)
  accuracy = correct / count * 100.0
  avg_loss = total_loss / len(train_loader)
  print(f"Epoch {epoch}:")
  print(f"\tAccuarcy: {accuracy}")
  print(f"\tLoss: {avg_loss}")
  torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
  }, 'checkpoint.pth')
  
