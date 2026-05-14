import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms

from config import BATCH_SIZE, DATASET_DIR, EPOCHS, LR, MODEL_PATH, SEED

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def fix_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def image_transform(train=False):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

def stratified_split_indices(dataset, val_fraction=0.2):
    rng = random.Random(SEED)
    class_to_indices = {}

    for index, (_, label) in enumerate(dataset.samples):
        class_to_indices.setdefault(label, []).append(index)

    train_indices = []
    val_indices = []
    for indices in class_to_indices.values():
        rng.shuffle(indices)
        if len(indices) == 1:
            train_indices.extend(indices)
            continue

        val_count = max(1, int(len(indices) * val_fraction))
        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices

def make_weighted_sampler(dataset, train_indices):
    train_labels = [dataset.samples[index][1] for index in train_indices]
    class_counts = np.bincount(train_labels, minlength=len(dataset.classes))
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = [class_weights[label] for label in train_labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

def make_loss_weights(dataset, train_indices):
    train_labels = [dataset.samples[index][1] for index in train_indices]
    class_counts = np.bincount(train_labels, minlength=len(dataset.classes))
    weights = 1.0 / np.maximum(class_counts, 1)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)

def prepare_dataloaders(dataset_dir=DATASET_DIR, batch_size=BATCH_SIZE):
    train_dataset_full = datasets.ImageFolder(dataset_dir, transform=image_transform(train=True))
    val_dataset_full = datasets.ImageFolder(dataset_dir, transform=image_transform(train=False))
    if len(train_dataset_full) == 0:
        raise RuntimeError(f"Dataset is empty: {dataset_dir}")

    print(f"Found classes: {len(train_dataset_full.classes)}")
    print(f"Found images: {len(train_dataset_full)}")

    train_indices, val_indices = stratified_split_indices(train_dataset_full)
    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)
    sampler = make_weighted_sampler(train_dataset_full, train_indices)
    loss_weights = make_loss_weights(train_dataset_full, train_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    return train_loader, val_loader, train_dataset_full.classes, loss_weights

def create_model(num_classes, pretrained=True, fine_tune=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    try:
        model = models.resnet18(weights=weights)
    except Exception as error:
        print(f"[WARN] Could not load pretrained weights: {error}")
        print("[WARN] Training ResNet18 from random initialization.")
        model = models.resnet18(weights=None)

    for parameter in model.parameters():
        parameter.requires_grad = False

    if fine_tune:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)

def evaluate(model, val_loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total if total else 0.0

def train_model(model, train_loader, val_loader, loss_weights, epochs=EPOCHS, lr=LR):
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        val_accuracy = evaluate(model, val_loader)
        avg_loss = running_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}, val_acc={val_accuracy:.3f}")

    return optimizer

def save_checkpoint(model, class_names, checkpoint_path=MODEL_PATH):
    checkpoint = {
        "model_state": model.state_dict(),
        "class_names": class_names,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved model: {checkpoint_path}")

def load_checkpoint(checkpoint_path=MODEL_PATH):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    class_names = checkpoint["class_names"]
    model = create_model(len(class_names), pretrained=False, fine_tune=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, class_names

def predict_image(model, image_path, class_names, top_k=5):
    image = Image.open(image_path).convert("RGB")
    input_tensor = image_transform(train=False)(image).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top_k = min(top_k, len(class_names))
        confidences, predicted_indices = torch.topk(probabilities, top_k, dim=1)

    return [
        (class_names[index], confidence)
        for index, confidence in zip(predicted_indices[0].tolist(), confidences[0].tolist())
    ]

def train_command(args):
    fix_seed()
    train_loader, val_loader, class_names, loss_weights = prepare_dataloaders(args.dataset_dir, args.batch_size)
    model = create_model(len(class_names), pretrained=True, fine_tune=True)
    optimizer = train_model(model, train_loader, val_loader, loss_weights, args.epochs, args.lr)
    save_checkpoint(model, class_names, args.model_path)

    print("\nCheck:")
    print("AdamW:", isinstance(optimizer, torch.optim.AdamW))
    print("Seed:", SEED)
    print("zero_grad before forward: OK")


def predict_command(args):
    if not args.model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {args.model_path}. Run training first."
        )

    model, class_names = load_checkpoint(args.model_path)
    predictions = predict_image(model, args.image, class_names, args.top_k)
    if args.top_k == 1:
        class_name, confidence = predictions[0]
        print(f"Prediction: {class_name} ({confidence:.2%})")
    else:
        print("Predictions:")
        for class_name, confidence in predictions:
            print(f"  {class_name}: {confidence:.2%}")

def parse_args():
    parser = argparse.ArgumentParser(description="Train and use Rambler food classifier.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train model on existing dataset.")
    train_parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    train_parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    train_parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    train_parser.add_argument("--epochs", type=int, default=EPOCHS)
    train_parser.add_argument("--lr", type=float, default=LR)

    predict_parser = subparsers.add_parser("predict", help="Predict category for one image.")
    predict_parser.add_argument("image", type=Path)
    predict_parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    predict_parser.add_argument("--top-k", type=int, default=1)

    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_args()
    if arguments.command == "train":
        train_command(arguments)
    elif arguments.command == "predict":
        predict_command(arguments)
