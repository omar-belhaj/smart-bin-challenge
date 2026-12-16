"""Train the model and keep its best version in model.pt.    Run: python train.py"""
import csv
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, IMAGE_SIZE, build_model, eval_transform, load_model, predict, save_model

# Your settings: change them, and write down what each change gives.
MODEL = "efficientnet_b0"        # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 1e-3                # for the new last layer
OLD_LAYERS_RATE = 1e-4              # for the layers that already know ImageNet (used only if FREEZE = False)
FREEZE = False                       # True: train only the last layer (fast) | False: train everything
AUGMENT = True                     # True: random changes on the training images
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# TO_DO 5: data augmentation. The photos are rotated, flipped and have different colours and lights:
# we show the model the same kind of variety, so that it looks at the material and not at the background.
augmented_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
train_transform = augmented_transform if AUGMENT else eval_transform


def make_loaders(val_share=0.2, seed=2):
    """Keep 20% of each class for validation: images the model never trains on.
    That is only 100 images: a difference of 2 or 3 points between two trainings may be luck."""
    train_set = ImageFolder("data/train", transform=train_transform)
    val_set = ImageFolder("data/train", transform=eval_transform)
    assert train_set.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    rng, train_ids, val_ids = random.Random(seed), [], []
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(train_set.targets) if y == c]
        rng.shuffle(ids)
        n = int(len(ids) * val_share)
        val_ids += ids[:n]
        train_ids += ids[n:]
    return (DataLoader(Subset(train_set, train_ids), BATCH_SIZE, shuffle=True),
            DataLoader(Subset(val_set, val_ids), BATCH_SIZE))


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training images. Return the average loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        optimizer.zero_grad()                   # forget the gradients of the previous batch
        outputs = model(images)                 # predictions (raw scores, no softmax here)
        loss = loss_fn(outputs, labels)         # how wrong are we?
        loss.backward()                         # compute the gradients
        optimizer.step()                        # update the weights

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: the predicted class is the one with the highest output.
        correct += (model(images).argmax(dim=1) == labels).sum().item()

    return correct / len(loader.dataset)


def mirror_accuracy(loader):
    """Validation accuracy of the saved model when we average each image with its mirror."""
    model, correct = load_model(), 0
    samples = [loader.dataset.dataset.samples[i] for i in loader.dataset.indices]
    for i in range(0, len(samples), BATCH_SIZE):
        part = samples[i:i + BATCH_SIZE]
        found = predict(model, [Image.open(f).convert("RGB") for f, _ in part], flip=True).argmax(dim=1)
        correct += (found == torch.tensor([y for _, y in part])).sum().item()
    return correct / len(samples)


def write_result(best, mirror):
    """Add one line to experiments.csv: the table of what we tried."""
    path = Path("experiments.csv")
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["model", "epochs", "freeze", "augment", "learning rate", "old layers rate", "validation accuracy", "with mirror"])
        writer.writerow([MODEL, EPOCHS, FREEZE, AUGMENT, LEARNING_RATE, "" if FREEZE else OLD_LAYERS_RATE, round(best, 3), round(mirror, 3)])


def main():
    torch.manual_seed(0)
    train_loader, val_loader = make_loaders()
    model = build_model(MODEL, freeze=FREEZE).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{MODEL} on {DEVICE}: {sum(p.numel() for p in trainable):,} parameters to train")
    last = model.fc if MODEL == "resnet18" else model.classifier[-1]
    groups = [{"params": list(last.parameters()), "lr": LEARNING_RATE}]
    if not FREEZE:      # small steps for the old layers: do not destroy what they know
        new = {id(p) for p in last.parameters()}
        groups.append({"params": [p for p in trainable if id(p) not in new], "lr": OLD_LAYERS_RATE})
    optimizer = torch.optim.AdamW(groups)
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    loss_fn = nn.CrossEntropyLoss()

    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        scheduler.step()
        accuracy = evaluate(model, val_loader)
        kept = ""
        if accuracy > best:
            best, kept = accuracy, "  <- saved"
            save_model(model, MODEL)
        print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  validation accuracy {accuracy:.1%}  ({time.time() - start:.0f} s){kept}")
    mirror = mirror_accuracy(val_loader)
    write_result(best, mirror)
    print(f"Same model, averaging each image with its mirror: {mirror:.1%}")
    print(f"Best validation accuracy: {best:.1%}. Now try it: streamlit run app.py")


if __name__ == "__main__":
    main()
