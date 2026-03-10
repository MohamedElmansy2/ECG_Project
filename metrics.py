import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix


def compute_accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    pred = output.argmax(dim=1)
    return (pred == target).sum().item() / target.size(0)


def compute_metrics(output: torch.Tensor, target: torch.Tensor) -> dict:
    return {"accuracy": compute_accuracy(output, target)}


def class_distribution(Y_onehot: np.ndarray, classes: list) -> dict:
    return {classes[i]: int(Y_onehot[:, i].sum()) for i in range(len(classes))}


def full_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: list) -> None:
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
