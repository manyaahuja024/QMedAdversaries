import json
import os

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


@torch.no_grad()
def predict(model, loader, device):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_indices = []

    for batch in loader:

        images = batch["image"].to(device)

        labels = batch["label"]

        indices = batch["index"]

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_labels.append(
            labels.cpu().numpy()
        )

        all_predictions.append(
            predictions.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

        all_indices.append(
            indices.cpu().numpy()
        )

    return (
        np.concatenate(all_labels),
        np.concatenate(all_predictions),
        np.concatenate(all_probabilities),
        np.concatenate(all_indices)
    )


def compute_metrics(
    labels,
    predictions,
    probabilities
):

    num_classes = probabilities.shape[1]

    metrics = {}

    metrics["accuracy"] = accuracy_score(
        labels,
        predictions
    )

    metrics["balanced_accuracy"] = balanced_accuracy_score(
        labels,
        predictions
    )

    metrics["precision_macro"] = precision_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    metrics["recall_macro"] = recall_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    metrics["f1_macro"] = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    try:

        if num_classes == 2:

            metrics["auroc"] = roc_auc_score(
                labels,
                probabilities[:, 1]
            )

        else:

            metrics["auroc"] = roc_auc_score(
                labels,
                probabilities,
                multi_class="ovr",
                average="macro"
            )

    except ValueError:

        metrics["auroc"] = None

    metrics["confusion_matrix"] = confusion_matrix(
        labels,
        predictions
    ).tolist()

    return metrics


def save_predictions(
    labels,
    predictions,
    probabilities,
    indices,
    output_path
):

    np.savez(
        output_path,
        labels=labels,
        predictions=predictions,
        probabilities=probabilities,
        indices=indices
    )


def save_metrics(
    metrics,
    output_path
):

    with open(output_path, "w") as f:

        json.dump(
            metrics,
            f,
            indent=2
        )