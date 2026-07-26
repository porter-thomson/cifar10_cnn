# CIFAR-10 CNN Classifier (PyTorch)
## By Porter Thomson, 88.30% Accuracy!

A convolutional neural network built with PyTorch to classify images from the CIFAR-10 dataset into 10 categories (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

This project follows an earlier Multilayer Perceptron (MLP) built in C++ (using Eigen) for MNIST digit classification. This project moves to PyTorch and a convolutional architecture to tackle a harder dataset (CIFAR-10: color images, more classes, more visual complexity)

## Architecture
The network is organized into three convolutional blocks, followed by two fully connected layers:
| Block | Layers | Channels | Output size |
|-------|--------|----------|-------------|
| 1 | Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool | 3 -> 32 -> 32 | 32x32 -> 16x16|
| 2 | Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool | 32 -> 64 -> 64 | 16x16 -> 8x8|
| 3 | Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool | 64 -> 128 -> 128 | 8x8 -> 4x4

### Design Rationale

#### Three Convolutional Blocks: 
Each block operates at a different level of abstraction, and stacking the three lets the network build a feature hierarchy.

#### Two Convolutional Passes per block with Batch Norm and ReLU:
Each block does two convolutional passes since downsampling with pooling loses a lot of spatial data. The second convolutional pass operates on the output of the first, extracting more refined features at the same spatial resolution before that information gets discarded. Batch Norm is used after both passes to normalize the layer's output distribution, and ReLU is used to introduce non-linearity. Without an activation function all convolutions could be represented by a single linear transformation, meaning the network wouldn't learn non-linear patterns.

#### Channel Progression (3->32->64->128):
The number of channels represents the number of distinct features being tracked at each stage, and it increases as spatial resolution decreases. The network starts at 3 channels to match the RGB input for CIFAR-10 then doubles after each block as the output size is halved.

#### Kernel Size:
The kernel size is 3x3 with padding=1, 3x3 is the standard default for CNN design. padding=1 preserves the spatial dimension of the feature map through each convolution. 

#### Max Pooling:
Max pooling preserves the strongest activation in each local region, which is good for classification tasks since detecting whether a strong feature is present matters more than its exact position. 

#### Fully Connected Layers:
After the convolutional blocks extract spatial features, the output is flattened to a single vector and passed through the fully connected layers to perform the actual classification decision. The intermediate FC1 (2048 -> 256) compresses the high-dimensional feature representation down to a smaller size. FC2 (256 -> 10) maps directly to the CIFAR-10 10 classes, producing one raw score per class

#### Adam optimizer:
The Adam optimizer uses an adaptive learning rate for each parameter as compared to a global learning rate. The Adam optimizer tends to converge faster and more reliably than regular gradient descent.


## Project Layout
```
cnn/
|- model.py           # Simple CNN class definition
|- data.py            # CIFAR-10 loading, transforms, DataLoaders
|- train.py           # Training loop with model checkpoints
|- evaluate.py        # Test set evaluation: accuracy, loss, confusion matrix
|- requirements.txt
|_ README.md
```

## Usage
Train (resumes automatically if `checkpoint.pth` exists):
```bash
python3 train.py
```

Evaluate a saved checkpoint on the test set:
```bash
python3 evaluate.py --path checkpoint.pth
```

Evaluate and save misclassified test images (organized into folders by true class):
```bash
python3 evaluate.py --path checkpoint.pth --save-misclassified
```
However, be aware that the images are only 32x32 pixels and are hard to make out when viewed at a full size on a modern screen.

## Results

On my first CNN model, after 10 epochs the training and testing accuracy was 86.05% and 82.44% respectively. I thought this was very promising because the model kept improving with each epoch. However after 20 epochs, the training and testing accuracy was 98.06% and 82.63%. This indicates that the model is overfitting since the training accuracy improved over the 10 epochs while the testing accuracy did not. Overfitting is when the model 'memorizes' the training data instead of generalizable patterns and thus fails to make accurate predictions on new, unseen data. The ~16 percentage point gap between training and testing accuracy at epoch 20 suggests the model was increasingly fitting noise specific to the training set rather than learning additional generalizable features.

To correct this, my second CNN model implemented data augmentation on the training set. With random cropping and random horizontal flip the model could better generalize patterns instead, without overfitting to the training data. Given this, after 10 epochs the training and testing accuracy was 85.48% and 83.61%. After 20 epochs, 90.42% and 86.3%, and after 30, 92.94% and 88.30%. After applying the random cropping and flipping to the training set, the difference between the training and testing accuracy decreased. Even though the model needed more epochs to reach the same training accuracy, it was better equipped to handle the overfitting problem and led to better results with the testing dataset.

```
Test Accuracy: 88.30%
Test Loss: 0.4207
Confusion Matrix:
            airplane  automobile  bird  cat  deer  dog  frog  horse  ship  truck
airplane         911           8    31    7     6    1     2      4    18     12
automobile         3         968     3    1     0    0     2      0     3     20
bird              23           0   865   33    37   15    15      8     3      1
cat                9           4    37  821    39   53    13     13     5      6
deer               8           3    34   32   892   11     6     13     1      0
dog                7           1    26  156    25  763     5     15     0      2
frog               6           2    31   35    33    3   885      2     2      1
horse              7           1    20   26    25   25     1    892     1      2
ship              39          13     6    9     0    0     1      0   918     14
truck             11          52     4    6     0    1     2      0     9    915
```

## References
- https://docs.pytorch.org/docs/2.13/index.html
PyTorch Documentation, used when looking up the methods and parameters for forward propagation (Conv2d, BatchNorm2d, MaxPool2d).
- https://www.youtube.com/watch?v=JHWqWIoac2I
Video walkthrough implenting a neural network in PyTorch.
- https://www.youtube.com/watch?v=tHL5STNJKag
More PyTorch walkthroughs...
- https://www.youtube.com/watch?v=YRhxdVk_sIs
Really great explanation of a CNN with visuals.
- https://www.youtube.com/watch?v=jDe5BAsT2-Y
Another video about CNN explanation
- https://medium.com/@BurtMcGurt/a-practical-guide-to-data-augmentation-in-pytorch-with-examples-and-visualizations-761ad5c2a903
Article on Data Augmentation with PyTorch
