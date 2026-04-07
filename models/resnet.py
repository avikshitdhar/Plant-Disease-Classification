import torchvision.models as models
import torch.nn as nn

def get_resnet(num_classes):
    model = models.resnet50(pretrained=True)
    
    # Replace final layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model