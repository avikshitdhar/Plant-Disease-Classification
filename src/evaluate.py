import torch
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def evaluate_model(model, data_loader, device="cpu"):
    model.eval()
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    return accuracy, np.array(all_preds), np.array(all_labels)


def print_metrics(y_true, y_pred, class_names):
    print("\n===== Classification Report =====")
    print(classification_report(y_true, y_pred, target_names=class_names))

    print("\n===== Confusion Matrix =====")
    print(confusion_matrix(y_true, y_pred))