import json
import os
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

DATA_DIR = "dataset_medicamentos"
MODEL_OUT = "vision_model.pth"
LABELS_OUT = "vision_labels.json"
BATCH_SIZE = 8
EPOCHS = 35
SEED = 42

torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_tf = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.12),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_splits(dataset: datasets.ImageFolder, test_size: float = 0.25):
    targets = dataset.targets
    num_samples = len(targets)
    class_counts = {idx: targets.count(idx) for idx in set(targets)}

    if len(class_counts) >= 2 and min(class_counts.values()) >= 2:
        n_val = max(len(class_counts), int(round(num_samples * test_size)))
        n_val = min(n_val, num_samples - len(class_counts))
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=SEED)
        train_idx, val_idx = next(splitter.split(range(num_samples), targets))
        return train_idx.tolist(), val_idx.tolist()

    perm = torch.randperm(num_samples).tolist()
    val_count = max(1, int(round(num_samples * test_size)))
    return perm[val_count:], perm[:val_count]


def main():
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"No existe la carpeta '{DATA_DIR}'.")

    base_ds = datasets.ImageFolder(DATA_DIR)
    class_names = base_ds.classes

    if len(class_names) < 2:
        raise ValueError("Se necesitan al menos 2 subcarpetas en dataset_medicamentos/.")

    train_ds = datasets.ImageFolder(DATA_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(DATA_DIR, transform=val_tf)

    train_idx, val_idx = build_splits(base_ds, test_size=0.25)
    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(val_ds, val_idx)

    print(f"Clases ({len(class_names)}): {class_names}")
    print(f"Entrenamiento: {len(train_subset)} | Validación: {len(val_subset)} | Dispositivo: {device}")

    train_loader = DataLoader(train_subset, batch_size=min(BATCH_SIZE, max(1, len(train_subset))), shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=min(BATCH_SIZE, max(1, len(val_subset))), shuffle=False)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.features[-1:].parameters():
        param.requires_grad = True

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, len(class_names)),
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([
        {"params": model.features[-1:].parameters(), "lr": 3e-5},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best_acc = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / max(1, len(train_subset))

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total if total else 0.0
        scheduler.step(val_acc)

        print(f"Época {epoch:02d}/{EPOCHS:02d} - Loss: {train_loss:.4f} - Precisión val: {val_acc:.2%} ({correct}/{total})")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_OUT)

    with open(LABELS_OUT, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    print(f"Listo. Mejor precisión validación: {best_acc:.2%}")


if __name__ == "__main__":
    main()