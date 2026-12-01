"""Датасеты, трансформации и загрузчики для Hyper-Kvasir."""

import os
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class HyperKvasirDataset(Dataset):
    def __init__(self, root_dir, transform=None, allowed_files=None, class_to_idx=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        allowed_set = set(allowed_files) if allowed_files is not None else None
        self.class_to_idx = dict(class_to_idx) if class_to_idx else {}

        raw_labels = []
        for dirpath, _, filenames in os.walk(root_dir):
            class_name = os.path.basename(dirpath)
            for file in filenames:
                if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                if allowed_set is not None and file not in allowed_set:
                    continue
                self.image_paths.append(os.path.join(dirpath, file))
                raw_labels.append(class_name)

        if not self.class_to_idx:
            self.classes = sorted(set(raw_labels))
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        else:
            self.classes = sorted(self.class_to_idx.keys(), key=lambda c: self.class_to_idx[c])

        self.labels = [self.class_to_idx[l] for l in raw_labels]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


class UnlabeledDataset(Dataset):
    def __init__(self, root_dir, transform=None, max_images=None, seed=42):
        self.image_paths = []
        for dirpath, _, filenames in os.walk(root_dir):
            for file in filenames:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.image_paths.append(os.path.join(dirpath, file))

        if max_images and len(self.image_paths) > max_images:
            import random
            random.seed(seed)
            self.image_paths = random.sample(self.image_paths, max_images)

        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, img_path


class CombinedDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


def create_dataloaders(root_dir, csv_path, csv_sep=";", val_fold=0, batch_size=32, num_workers=0):
    df = pd.read_csv(csv_path, sep=csv_sep)
    val_files = df[df['split-index'] == val_fold]['file-name'].tolist()
    train_files = df[df['split-index'] != val_fold]['file-name'].tolist()

    base_dataset = HyperKvasirDataset(root_dir=root_dir)
    class_to_idx = base_dataset.class_to_idx
    num_classes = len(class_to_idx)

    train_dataset = HyperKvasirDataset(
        root_dir=root_dir, transform=train_transform,
        allowed_files=train_files, class_to_idx=class_to_idx
    )
    val_dataset = HyperKvasirDataset(
        root_dir=root_dir, transform=val_transform,
        allowed_files=val_files, class_to_idx=class_to_idx
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, num_classes, base_dataset