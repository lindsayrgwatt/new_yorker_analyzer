import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, models
from dataset import MagazineDataset
from tqdm import tqdm
import os
import glob
from sklearn.model_selection import train_test_split

import logging

def setup_logging(log_file="training.log"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def train_model(data_dir, output_model, num_epochs=10, batch_size=16):
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Device configuration
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS (Metal Performance Shaders) acceleration.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using CUDA acceleration.")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU. Warning: Training will be slow.")

    # Transforms
    # Resize to (Height, Width) = (512, 352) to maintain aspect ratio ~0.7
    # Add Data Augmentation for Training
    train_transform = transforms.Compose([
        transforms.Resize((512, 352)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=5, shear=5, scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Validation transform (No augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((512, 352)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset
    logger.info(f"Loading dataset from {data_dir}...")
    
    # Find all PDF files
    all_pdf_files = glob.glob(os.path.join(data_dir, "training_data_*.pdf"))
    if not all_pdf_files:
        logger.error("No data found. Check your directory.")
        return
        
    # Split by FILE, not by page. This prevents data leakage (pages from same doc in both sets)
    # and allows us to apply different transforms.
    train_files, val_files = train_test_split(all_pdf_files, test_size=0.2, random_state=42)
    
    logger.info(f"Training files: {len(train_files)}")
    logger.info(f"Validation files: {len(val_files)}")

    # Create separate datasets
    train_dataset = MagazineDataset(data_dir, pdf_files=train_files, transform=train_transform)
    val_dataset = MagazineDataset(data_dir, pdf_files=val_files, transform=val_transform)
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Model
    logger.info("Initializing ResNet18...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False
    
    # Modify final layer for 3 classes (Col1, Col2, Col3)
    # This creates a new layer, which by default has requires_grad=True
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 3)
    
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.BCEWithLogitsLoss()
    # Only optimize parameters that require gradients (the final layer)
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

    # Training Loop
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': loss.item()})
            
        epoch_loss = running_loss / len(train_dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                # Accuracy (Exact Match for simplicity in logging, though strict)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct += (preds == labels).all(dim=1).sum().item()
                total += labels.size(0)
        
        val_loss = val_loss / len(val_dataset)
        val_acc = correct / total
        
        logger.info(f"Epoch {epoch+1} Loss: {epoch_loss:.4f} Val Loss: {val_loss:.4f} Val Acc: {val_acc:.2%}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_model)
            logger.info(f"Saved best model to {output_model}")

    logger.info("Training complete.")
    
    # Generate Final Report
    logger.info("Generating Final Classification Report...")
    model.load_state_dict(torch.load(output_model, map_location=device))
    generate_report(model, val_loader, device, logger)

def generate_report(model, val_loader, device, logger):
    model.eval()
    
    # Store results: key = tuple(target), value = {'total': 0, 'correct': 0}
    # Configs: (1,1,1), (1,1,0), etc.
    stats = {}
    
    # Initialize all 8 configs
    import itertools
    for config in itertools.product([0, 1], repeat=3):
        # Convert to float tuple for matching tensor output
        key = tuple(float(x) for x in config)
        stats[key] = {'total': 0, 'correct': 0}
        
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            
            for i in range(len(labels)):
                target = tuple(labels[i].tolist())
                pred = tuple(preds[i].tolist())
                
                # Ensure key exists (it should)
                if target not in stats:
                    stats[target] = {'total': 0, 'correct': 0}
                    
                stats[target]['total'] += 1
                if target == pred:
                    stats[target]['correct'] += 1
                    
    # Print Report
    logger.info("\n" + "="*40)
    logger.info("CONFUSION MATRIX (Config | Total | Correct | Acc)")
    logger.info("="*40)
    
    # Sort keys for consistent output (reverse to match user example 1 1 1 first)
    sorted_keys = sorted(stats.keys(), reverse=True)
    
    for key in sorted_keys:
        data = stats[key]
        total = data['total']
        correct = data['correct']
        acc = (correct / total * 100) if total > 0 else 0.0
        
        # Format key: 1.0 1.0 1.0 -> 1 1 1
        key_str = " ".join(str(int(k)) for k in key)
        
        logger.info(f"{key_str} {total} {correct} {acc:.0f}%")
        
    logger.info("="*40 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="training_data")
    parser.add_argument("--output", default="resnet_model.pth")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    
    train_model(args.data_dir, args.output, args.epochs)
