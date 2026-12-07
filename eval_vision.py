import json
import os
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, models, transforms

MODEL_PATH = "vision_model.pth"
LABELS_PATH = "vision_labels.json"
VAL_DIR = os.path.join("dataset_medicamentos", "val")


def load_labels(path: str = LABELS_PATH) -> list[str]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def load_model(num_classes: int, device: torch.device, model_path: str = MODEL_PATH):
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, num_classes),
    )
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def evaluate_classifier(val_dir: str = VAL_DIR) -> dict:
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"No existe el directorio de validación: {val_dir}")

    labels = load_labels()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(root=val_dir, transform=transform)
    if not labels:
        labels = dataset.classes

    num_classes = len(labels)
    model = load_model(num_classes=num_classes, device=device)

    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    total = 0
    correct = 0
    confidences = []

    with torch.no_grad():
        for img_path, true_idx in dataset.samples:
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            conf, pred_idx = torch.max(probs, dim=0)

            t_i = int(true_idx)
            p_i = int(pred_idx.item())
            conf_val = float(conf.item())

            confusion[t_i][p_i] += 1
            total += 1
            confidences.append(conf_val)
            if t_i == p_i:
                correct += 1

    per_class = {}
    for i, class_name in enumerate(labels):
        tp = confusion[i][i]
        fp = sum(confusion[r][i] for r in range(num_classes)) - tp
        fn = sum(confusion[i][c] for c in range(num_classes)) - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        support = tp + fn

        per_class[class_name] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    accuracy = correct / total if total > 0 else 0.0
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    metrics = {
        "total_samples": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "mean_confidence": round(mean_confidence, 4),
        "labels": labels,
        "confusion_matrix": confusion,
        "per_class": per_class,
    }
    return metrics


if __name__ == "__main__":
    results = evaluate_classifier()
    print(json.dumps(results, ensure_ascii=False, indent=2))