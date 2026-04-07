import torchvision.models as models
import torch.nn as nn

def get_vgg(num_classes):
    model = models.vgg16(pretrained=True)
    
    # Replace classifier
    model.classifier[6] = nn.Linear(
        model.classifier[6].in_features,
        num_classes
    )
    
    return model