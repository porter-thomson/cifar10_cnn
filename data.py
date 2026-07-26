import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(batch_size = 64):
  train_loader = get_trainloader
  test_loader = get_testloader
  return train_loader, test_loader

def get_trainloader(batch_size = 64):
  train_transform = transforms.Compose([
      transforms.RandomCrop(32, padding=4),
      transforms.RandomHorizontalFlip(),
      transforms.ToTensor(),
      transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
  ])
  train_dataset = datasets.CIFAR10(root = '.data', train = True, download = True, transform = train_transform)
  train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
  
  return train_loader

def get_testloader(batch_size = 64):
  test_transform = transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
  ])
  test_dataset = datasets.CIFAR10(root = '.data', train = False, download = True, transform = test_transform)
  test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)
  
  return test_loader