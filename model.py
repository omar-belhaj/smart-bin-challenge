"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224
FLIP_AT_TEST = False       # True: average the predictions of each image and of its mirror image

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(name, pretrained=True, freeze=False):
    """Return the network `name` with 5 outputs, one per class.
    freeze=True: only the new last layer learns. freeze=False: the whole network learns."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1: adapt the network to our 5 classes.
    if freeze:
        for p in model.parameters():
            p.requires_grad = False
    # The new layer is created after the freeze, so it can always learn.
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))

    return model


@torch.no_grad()
def predict(model, images, flip=None):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2: images -> probabilities.
    device = next(model.parameters()).device
    batch = torch.stack([eval_transform(image) for image in images]).to(device)
    probabilities = torch.softmax(model(batch), dim=1)
    if FLIP_AT_TEST if flip is None else flip:
        mirror = torch.flip(batch, dims=[3])        # dimension 3 = width
        probabilities = (probabilities + torch.softmax(model(mirror), dim=1)) / 2
    return probabilities.cpu()


def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict()}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["name"], pretrained=False)
    model.load_state_dict(saved["weights"])
    return model.eval()
