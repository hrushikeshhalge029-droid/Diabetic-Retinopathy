import os
import copy
from pathlib import Path
import csv

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
import numpy as np

# ─── Configuration ───
DATA_DIR = Path(r"d:\final_project_2\data\MMRDR-CFP")
CSV_PATH = DATA_DIR / "FP.csv"
MODELS_DIR = Path(r"d:\final_project_2\models")
MODEL_SAVE_PATH = MODELS_DIR / "dr_classifier.pth"
IMG_SIZE = 224
BATCH_SIZE = 32
PHASE_1_EPOCHS = 10
PHASE_2_EPOCHS = 25
NUM_CLASSES = 5

class DRDataset(Dataset):
    def __init__(self, data_dir, csv_file, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.targets = []
        
        if not self.data_dir.exists() or not csv_file.exists():
            print(f"Dataset missing at {self.data_dir}")
            return
            
        with open(csv_file, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = self.data_dir / row['image']
                # Crucial check: make sure file exists since download was partial
                if img_path.exists():
                    self.samples.append(img_path)
                    self.targets.append(int(row['grade']))
        
        print(f"Loaded {len(self.samples)} valid images out of CSV rows.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        target = self.targets[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            # Fully load to trigger exceptions on truncated chunks
            image.load()
        except OSError:
            # If the image is truncated due to a missing zip part, grab a random different image seamlessly
            import random
            return self.__getitem__(random.randint(0, len(self.samples) - 1))
        
        if self.transform:
            image = self.transform(image)
            
        return image, target


def create_model():
    """Load pretrained EfficientNet-B0 and modify the classifier head."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)
    
    for param in model.parameters():
        param.requires_grad = False
        
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, NUM_CLASSES)
    )
    return model

def get_data_loaders():
    transform_train = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    transform_val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    full_dataset = DRDataset(DATA_DIR, CSV_PATH, transform=transform_train)
    
    if len(full_dataset) == 0:
        raise RuntimeError("No valid images found in dataset.")
        
    # Validation split manually (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # We can't deepcopy the DRDataset effectively and change transform easily 
    # without breaking subsets. A quick workaround:
    indices = torch.randperm(len(full_dataset)).tolist()
    train_indices, val_indices = indices[:train_size], indices[train_size:]
    
    train_targets = [full_dataset.targets[i] for i in train_indices]
    
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    
    val_dataset_base = DRDataset(DATA_DIR, CSV_PATH, transform=transform_val)
    val_dataset = torch.utils.data.Subset(val_dataset_base, val_indices)

    # Class imbalance handling
    class_counts = np.bincount(train_targets, minlength=NUM_CLASSES)
    # Avoid div by zero
    class_counts = np.where(class_counts == 0, 1, class_counts)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in train_targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    # Windows DataLoader multiprocessing requires if __name__ main, we just use 0 here for simplicity
    # to avoid spawn errors in notebooks/scripts if not structured properly.
    num_workers = 0 
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, {"train": train_size, "val": val_size}

def train_model():
    print(f"Data Directory: {DATA_DIR}")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    model = create_model().to(device)
    train_loader, val_loader, dataset_sizes = get_data_loaders()
    print(f"Dataset sizes: {dataset_sizes}")
    
    criterion = nn.CrossEntropyLoss()
    
    # ─── Phase 1: Train Head Only ───
    print("\n" + "="*40)
    print("PHASE 1: Training classifier head only")
    print("="*40)
    
    optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3)
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(PHASE_1_EPOCHS):
        model.train()
        running_loss, running_corrects = 0.0, 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
        train_loss = running_loss / dataset_sizes['train']
        train_acc = running_corrects.double() / dataset_sizes['train']
        
        model.eval()
        val_loss, val_corrects = 0.0, 0
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.set_grad_enabled(False):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            val_corrects += torch.sum(preds == labels.data)
            
        val_loss = val_loss / dataset_sizes['val']
        val_acc = val_corrects.double() / dataset_sizes['val']
        
        print(f"Epoch {epoch+1}/{PHASE_1_EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
    # ─── Phase 2: Fine-tune all layers ───
    print("\n" + "="*40)
    print("PHASE 2: Fine-tuning all layers")
    print("="*40)
    
    for param in model.parameters():
        param.requires_grad = True
        
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PHASE_2_EPOCHS)
    
    for epoch in range(PHASE_2_EPOCHS):
        model.train()
        running_loss, running_corrects = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
        
        scheduler.step()
        train_loss = running_loss / dataset_sizes['train']
        train_acc = running_corrects.double() / dataset_sizes['train']
        
        model.eval()
        val_loss, val_corrects = 0.0, 0
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.set_grad_enabled(False):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            val_corrects += torch.sum(preds == labels.data)
            
        val_loss = val_loss / dataset_sizes['val']
        val_acc = val_corrects.double() / dataset_sizes['val']
        
        print(f"Epoch {epoch+1}/{PHASE_2_EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            
    print(f"\nTraining complete. Best Validation Accuracy: {best_acc:.4f}")
    
    model.load_state_dict(best_model_wts)
    torch.save({
        'num_classes': NUM_CLASSES,
        'img_size': IMG_SIZE,
        'model_state_dict': model.state_dict(),
    }, MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()
