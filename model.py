import torch.nn as nn
import torchvision.models as models

class CIFARResNet10(nn.Module):
    def __init__(self, num_classes=10, weights=None):
        super(CIFARResNet10, self).__init__()
        # load ResNet18 (or similar) but small
        self.model = models.resnet18(weights=weights)
        
        # fix typo: kernel_size instead of kernal_size
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()  # CIFAR images are small (32x32)
        
        # replace final FC for CIFAR classes
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
