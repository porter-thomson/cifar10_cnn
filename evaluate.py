import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import argparse
import pandas as pd
from model import SimpleCNN
from data import get_testloader
from sklearn.metrics import confusion_matrix
from pathlib import Path

# Parses arguments
parser = argparse.ArgumentParser()
parser.add_argument('--path', type = str, required = True, help = 'Path to model file')
parser.add_argument('--save-misclassified', action = 'store_true', help = 'Save misclassified test images to disk')
args = parser.parse_args()

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
if args.save_misclassified:
  misclassified_count = 0
  misclassified_folder = Path("misclassified")
  misclassified_folder.mkdir(parents = True, exist_ok = True)
  for label in class_names:
    label_folder = Path(misclassified_folder / label)
    label_folder.mkdir(parents = True, exist_ok = True)

# Loads the data and initializes the model with the correct weights.
test_loader = get_testloader(batch_size = 64)
model = SimpleCNN()
criterion = torch.nn.CrossEntropyLoss()
path = torch.load(args.path)
model.load_state_dict(path['model_state_dict'])

all_labels = []
all_predictions = []
correct, total_loss, count = 0, 0.0, 0
model.eval()

# Forward pass
with torch.no_grad():
  for images, labels in test_loader:
    outputs = model(images)
    loss = criterion(outputs, labels)
    value, predicted = torch.max(outputs, 1)
    correct += (predicted == labels).sum().item()
    total_loss += loss.item()
    count += labels.size(0)
    all_predictions += predicted.tolist()
    all_labels += labels.tolist()
    if args.save_misclassified:
      for i in range(len(labels)):
        if predicted[i] != labels[i]:
          denorm = images[i] * 0.5 + 0.5
          filename = f"predicted-{class_names[predicted[i].item()]}_{misclassified_count}.png"
          filepath = misclassified_folder / class_names[labels[i].item()] / filename
          misclassified_count += 1
          torchvision.utils.save_image(denorm, filepath)

cm = confusion_matrix(all_labels, all_predictions)
accuracy = correct / count * 100.0
avg_loss = total_loss / len(test_loader)
print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Test Loss: {avg_loss:.4f}")
print("Confusion Matrix:")

cm_df = pd.DataFrame(cm, index = class_names, columns = class_names)
print(cm_df)