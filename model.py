import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
  def forward(self, x):
    # x shape (batch, 3, 32, 32)
    
    # Convolution operation
    x = self.block1_conv1(x)
    # Normalizes feature maps.
    x = self.block1_n1(x)
    # ReLU activation to introduce non-linearity
    x = F.relu(x)

    x = self.block1_conv2(x)
    x = self.block1_n2(x)
    x = F.relu(x)
    
    x = self.pool(x)
    
    # Block 2
    x = self.block2_conv1(x)
    x = self.block2_n1(x)
    x = F.relu(x)
    x = self.block2_conv2(x)
    x = self.block2_n2(x)
    x = F.relu(x)
    x = self.pool(x)
    
    # Block 3
    x = self.block3_conv1(x)
    x = self.block3_n1(x)
    x = F.relu(x)
    x = self.block3_conv2(x)
    x = self.block3_n2(x)
    x = F.relu(x)
    x = self.pool(x)
    
    x = x.view(-1, 2048)
    
    x = self.fc1(x)
    x = F.relu(x)
    x = self.fc2(x)
    return x

  def __init__(self):
    super().__init__()
    self.block1_conv1 = nn.Conv2d(in_channels = 3, out_channels = 32, kernel_size = 3, padding = 1)
    self.block1_n1 = nn.BatchNorm2d(32)
    
    self.block1_conv2 = nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = 3, padding = 1)
    self.block1_n2 = nn.BatchNorm2d(32)
    
    # Block 2
    self.block2_conv1 = nn.Conv2d(in_channels = 32, out_channels = 64, kernel_size = 3, padding = 1)
    self.block2_n1 = nn.BatchNorm2d(64)
    self.block2_conv2 = nn.Conv2d(in_channels = 64, out_channels = 64, kernel_size = 3, padding = 1)
    self.block2_n2 = nn.BatchNorm2d(64)
    
    # Block 3
    self.block3_conv1 = nn.Conv2d(in_channels = 64, out_channels = 128, kernel_size = 3, padding = 1)
    self.block3_n1 = nn.BatchNorm2d(128)
    self.block3_conv2 = nn.Conv2d(in_channels = 128, out_channels = 128, kernel_size = 3, padding = 1)
    self.block3_n2 = nn.BatchNorm2d(128)
    
    self.pool = nn.MaxPool2d(kernel_size = 2, stride = 2)
    
    self.fc1 = nn.Linear(2048, 256)
    self.fc2 = nn.Linear(256, 10)

