import torch
import os
import numpy as np

# Dataset
from src.dataset import get_dataloaders

# Training
from src.train import train_model

# Evaluation
from src.evaluate import evaluate_model, print_metrics

# Ensemble
from src.ensemble import (
    get_predictions,
    ensemble_average,
    ensemble_weighted,
    get_final_predictions
)

# Models
from models.resnet import get_resnet
from models.mobilenet import get_mobilenet
from models.vgg import get_vgg
from models.efficientnet import get_efficientnet


def main():
    # 🔧 CONFIG
    data_dir = "dataset/PlantVillage"
    batch_size = 32
    epochs = 5
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}")

    # 📦 Load data
    train_loader, val_loader, classes = get_dataloaders(data_dir, batch_size)
    num_classes = len(classes)

    print(f"Classes: {classes}")

    # 🧠 Initialize models
    models_dict = {
        "resnet": get_resnet(num_classes),
        "mobilenet": get_mobilenet(num_classes),
        "vgg": get_vgg(num_classes),
        "efficientnet": get_efficientnet(num_classes),
    }

    trained_models = {}

    # 🚀 Train all models
    for name, model in models_dict.items():
        print(f"\n===== Training {name} =====")

        trained_model = train_model(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            device=device
        )

        trained_models[name] = trained_model

        # 💾 Save model
        os.makedirs("saved_models", exist_ok=True)
        torch.save(trained_model.state_dict(), f"saved_models/{name}.pth")

    # 📊 Evaluate individual models
    print("\n===== Individual Model Performance =====")
    accuracies = {}

    all_preds_dict = {}
    true_labels = None

    for name, model in trained_models.items():
        acc, preds, labels = evaluate_model(model, val_loader, device)
        accuracies[name] = acc
        all_preds_dict[name] = preds

        if true_labels is None:
            true_labels = labels  # same for all models

        print(f"\n{name.upper()} RESULTS")
        print(f"Accuracy: {acc:.4f}")
        print_metrics(labels, preds, classes)

    # 🔥 Get probabilities for ensemble
    print("\n===== Running Ensemble =====")

    prob_list = []

    for name, model in trained_models.items():
        probs = get_predictions(model, val_loader, device)
        prob_list.append(probs)

    # 🔹 Average Ensemble
    avg_probs = ensemble_average(prob_list)
    avg_preds = get_final_predictions(avg_probs).numpy()

    # 🔹 Weighted Ensemble
    total_acc = sum(accuracies.values())
    weights = [accuracies[name] / total_acc for name in trained_models]

    weighted_probs = ensemble_weighted(prob_list, weights)
    weighted_preds = get_final_predictions(weighted_probs).numpy()

    # 📊 Ensemble Metrics
    print("\n===== ENSEMBLE (AVERAGE) =====")
    print_metrics(true_labels, avg_preds, classes)

    print("\n===== ENSEMBLE (WEIGHTED) =====")
    print_metrics(true_labels, weighted_preds, classes)


if __name__ == "__main__":
    main()