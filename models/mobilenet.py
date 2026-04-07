import torchvision.models as models
import torch.nn as nn

def get_mobilenet(num_classes):
    model = models.mobilenet_v2(pretrained=True)
    
    # Replace classifier
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )
    
    return model