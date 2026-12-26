"""Shared components for the nested group-aware EfficientNet-B4 study.

Preprocessing, augmentation, focal loss, sampler and the EfficientNet-B4 head follow the archived
pipeline (archived_pipeline/stageA_highres_preprocess.py, stageB_highres_train.py) exactly.
"""
import hashlib
import os
import random

import cv2
import numpy as np

IMG_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- preprocessing
def crop_image_from_gray(img, tol=7):
    """Crop near-black borders (identical to archived stageA)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if img[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape[0] == 0:
        return img
    return np.stack([img[:, :, c][np.ix_(mask.any(1), mask.any(0))] for c in range(3)], axis=-1)


def ben_preprocess(path_in, path_out, size=IMG_SIZE):
    """Read, crop, resize to size x size, Ben-Graham illumination normalisation, save JPEG (BGR)."""
    img = cv2.imread(path_in)
    if img is None:
        return False
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = crop_image_from_gray(img)
    img = cv2.resize(img, (size, size))
    k = int(size / 10)
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    img = cv2.addWeighted(img, 4, blurred, -4, 128)
    cv2.imwrite(path_out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return True


# ----------------------------------------------------------------------------- utilities
def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- torch parts
def get_transforms():
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    train_tf = A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=60, p=0.7),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    eval_tf = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
    return train_tf, eval_tf


def make_dataset_class():
    import torch
    from torch.utils.data import Dataset

    class FundusDataset(Dataset):
        """df needs columns image_id, label, path (absolute path of the preprocessed JPEG)."""
        def __init__(self, df, transform):
            self.paths = df["path"].tolist()
            self.labels = df["label"].astype(int).tolist()
            self.ids = df["image_id"].astype(str).tolist()
            self.transform = transform

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            img = cv2.imread(self.paths[i])
            if img is None:
                raise FileNotFoundError(self.paths[i])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = self.transform(image=img)["image"]
            return img, torch.tensor(self.labels[i], dtype=torch.long), i

    return FundusDataset


def make_focal_loss():
    import torch
    import torch.nn as nn

    class FocalLoss(nn.Module):
        def __init__(self, alpha=1.0, gamma=2.0):
            super().__init__()
            self.alpha, self.gamma = alpha, gamma
            self.ce = nn.CrossEntropyLoss(reduction="none")

        def forward(self, logits, targets):
            ce = self.ce(logits, targets)
            pt = torch.exp(-ce)
            return (self.alpha * (1 - pt) ** self.gamma * ce).mean()

    return FocalLoss


BACKBONES = ("efficientnet_b4", "resnet50", "densenet121")


def create_model(backbone, num_classes=5, pretrained=True):
    import torch.nn as nn
    from torchvision import models
    if backbone == "efficientnet_b4":
        m = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        wname = "EfficientNet_B4_Weights.IMAGENET1K_V1"
    elif backbone == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        wname = "ResNet50_Weights.IMAGENET1K_V2"
    elif backbone == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        wname = "DenseNet121_Weights.IMAGENET1K_V1"
    else:
        raise ValueError(backbone)
    return m, wname


def quick_metrics(y, p, prob=None):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
    out = {
        "acc": accuracy_score(y, p),
        "bal_acc": balanced_accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro", labels=list(range(5)), zero_division=0),
        "qwk": cohen_kappa_score(y, p, weights="quadratic", labels=list(range(5))),
    }
    if prob is not None:
        pr = np.clip(prob[np.arange(len(y)), y], 1e-15, 1)
        out["nll"] = float(-np.log(pr).mean())
    return out
