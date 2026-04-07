from calendar import EPOCH
from pyexpat import model
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from collections import Counter
import matplotlib.pyplot as plt
import os

def main():
    # -----------------------------
    # Windows-safe multiprocessing
    # -----------------------------
    torch.multiprocessing.freeze_support()
    
    # -----------------------------
    # Device
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # -----------------------------
    # Hyperparameters
    # -----------------------------
    BATCH_SIZE = 64
    LR = 5e-4
    EPOCHS = 15
    NUM_CLASSES = 7

    # -----------------------------
    # Transforms
    # -----------------------------
    train_transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    val_transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # -----------------------------
    # Datasets
    # -----------------------------
    train_dataset = datasets.ImageFolder(
        r"C:\Users\User\emotion-backend\emotion-backend\datasets\face\train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        r"C:\Users\User\emotion-backend\emotion-backend\datasets\face\test",
        transform=val_transform
    )

    # -----------------------------
    # DataLoaders
    # -----------------------------
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("Classes:", train_dataset.classes)

    # -----------------------------
    # Class weights
    # -----------------------------
    targets = [y for _, y in train_dataset.samples]
    class_count = Counter(targets)
    weights = torch.tensor([1.0 / class_count[i] for i in range(NUM_CLASSES)], dtype=torch.float).to(device)

    # -----------------------------
    # CNN Model
    # -----------------------------
    class FER_CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 64, 3, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(64),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),

                nn.Conv2d(64, 128, 5, padding=2),
                nn.ReLU(),
                nn.BatchNorm2d(128),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),

                nn.Conv2d(128, 256, 3, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(256),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),

                nn.Conv2d(256, 512, 3, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(512),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
            )

            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(512*3*3, 256),
                nn.ReLU(),
                nn.BatchNorm1d(256),
                nn.Dropout(0.25),

                nn.Linear(256, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.25),

                nn.Linear(512, NUM_CLASSES)
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    model = FER_CNN().to(device)

    # -----------------------------
    # Loss & Optimizer
    # -----------------------------
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # -----------------------------
    # Training Loop
    # -----------------------------
    train_acc, train_loss, val_acc, val_loss = [], [], [], []

    def run_epoch(loader, train=True):
        model.train() if train else model.eval()
        loss_sum, correct, total = 0, 0, 0
        with torch.set_grad_enabled(train):
            for x, y in loader:
                x, y = x.to(device), y.to(device)

                if train:
                    optimizer.zero_grad()

                out = model(x)
                loss = criterion(out, y)

                if train:
                    loss.backward()
                    optimizer.step()

                loss_sum += loss.item()
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
        return loss_sum / len(loader), correct / total

    for epoch in range(EPOCHS):
        tr_l, tr_a = run_epoch(train_loader, True)
        va_l, va_a = run_epoch(val_loader, False)
        train_loss.append(tr_l)
        train_acc.append(tr_a)
        val_loss.append(va_l)
        val_acc.append(va_a)
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Acc: {tr_a:.4f} | Val Acc: {va_a:.4f}")

    # -----------------------------
    # Accuracy / Loss Plots
    # -----------------------------
    plt.figure(figsize=(8,5))
    plt.plot(train_acc, label="Train Accuracy")
    plt.plot(val_acc, label="Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    plt.figure(figsize=(8,5))
    plt.plot(train_loss, label="Train Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    # -----------------------------
    # Prediction Gallery (10 images)
    # -----------------------------
    model.eval()
    plt.figure(figsize=(12,6))
    shown = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)

            for i in range(x.size(0)):
                if shown >= 10:
                    break
                img = x[i].cpu().squeeze()
                true = train_dataset.classes[y[i]]
                pred = train_dataset.classes[preds[i]]
                plt.subplot(2,5,shown+1)
                plt.imshow(img, cmap="gray")
                plt.title(f"T: {true}\nP: {pred}", color="green" if true==pred else "red")
                plt.axis("off")
                shown += 1
            if shown >= 10:
                break
    plt.suptitle("Prediction Gallery", fontsize=14)
    plt.show()



    os.makedirs("saved_models", exist_ok=True)
    torch.save(model.state_dict(), "saved_models/face2.pt")
    print("Model saved!")

if __name__ == "__main__":
    main()
