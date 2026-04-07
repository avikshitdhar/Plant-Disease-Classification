import torch
import torch.nn.functional as F

def get_predictions(model, data_loader, device="cpu"):
    model.eval()
    probs = []

    with torch.no_grad():
        for images, _ in data_loader:
            images = images.to(device)
            outputs = model(images)
            prob = F.softmax(outputs, dim=1)
            probs.append(prob.cpu())

    return torch.cat(probs)


# 🔹 Simple averaging
def ensemble_average(pred_list):
    return sum(pred_list) / len(pred_list)


# 🔹 Weighted ensemble
def ensemble_weighted(pred_list, weights):
    final = 0
    for pred, w in zip(pred_list, weights):
        final += w * pred
    return final


def get_final_predictions(ensemble_probs):
    _, preds = torch.max(ensemble_probs, 1)
    return preds