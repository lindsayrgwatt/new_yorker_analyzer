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
    # Resize to (Height, Width) = (512, 128) for single column
    # Add Data Augmentation for Training
    train_transform = transforms.Compose([
        transforms.Resize((512, 128)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=5, shear=5, scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Validation transform (No augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((512, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset
    logger.info(f"Loading dataset from {data_dir}...")
    
    # K-Fold Cross Validation
    from sklearn.model_selection import KFold
    import numpy as np
    from classify_dl import classify_pdf # Import for validation PDF generation
    
    # Find all PDF files
    all_pdf_files = np.array(sorted(glob.glob(os.path.join(data_dir, "training_data_*.pdf"))))
    if len(all_pdf_files) == 0:
        logger.error("No data found. Check your directory.")
        return
        
    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    best_overall_acc = 0.0
    best_fold_idx = -1
    
    # Store validation files for the best fold to generate PDF later
    best_val_files = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(all_pdf_files)):
        logger.info(f"\n{'='*20} Fold {fold+1}/{k_folds} {'='*20}")
        
        train_files = all_pdf_files[train_idx]
        val_files = all_pdf_files[val_idx]
        
        logger.info(f"Training files: {len(train_files)}")
        logger.info(f"Validation files: {len(val_files)}")

        # Create separate datasets
        train_dataset = MagazineDataset(data_dir, pdf_files=train_files, transform=train_transform)
        val_dataset = MagazineDataset(data_dir, pdf_files=val_files, transform=val_transform)
        
        logger.info(f"Training samples (columns): {len(train_dataset)}")
        logger.info(f"Validation samples (columns): {len(val_dataset)}")

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        # Model (Reset for each fold)
        logger.info("Initializing ResNet18...")
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # Freeze early layers, unfreeze later ones for fine-tuning
        for name, param in model.named_parameters():
            if "layer4" in name or "fc" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        
        # Modify final layer for 1 class (Binary: Ad vs Text)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 1)
        
        model = model.to(device)

        # Loss and Optimizer
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)

        # Training Loop with Early Stopping
        best_val_loss = float('inf')
        patience = 5
        patience_counter = 0
        
        # Temp model path for this fold
        fold_model_path = f"resnet_fold_{fold+1}.pth"
        
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f"Fold {fold+1} Epoch {epoch+1}/{num_epochs}")
            for images, labels in pbar:
                images = images.to(device)
                labels = labels.to(device).unsqueeze(1) # Match shape [B, 1]
                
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
                    labels = labels.to(device).unsqueeze(1)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * images.size(0)
                    
                    # Accuracy
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
            
            val_loss = val_loss / len(val_dataset)
            val_acc = correct / total
            
            logger.info(f"Fold {fold+1} Epoch {epoch+1} Loss: {epoch_loss:.4f} Val Loss: {val_loss:.4f} Val Acc: {val_acc:.2%}")
            
            # Early Stopping Check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), fold_model_path)
                logger.info(f"Saved best model for fold {fold+1}")
                
                # Check if this is the best overall model
                if val_acc > best_overall_acc:
                    best_overall_acc = val_acc
                    best_fold_idx = fold
                    best_val_files = val_files
                    # Save as the main output model
                    torch.save(model.state_dict(), output_model)
                    logger.info(f"New overall best model! Saved to {output_model}")
            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience {patience_counter}/{patience}")
                
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered for Fold {fold+1}")
                break

    logger.info("Training complete.")
    logger.info(f"Best Fold: {best_fold_idx+1} with Acc: {best_overall_acc:.2%}")
    
    # Generate Final Report using the best model
    logger.info("Generating Final Classification Report...")
    
    # Re-create dataset/loader for the best validation set to print stats
    best_val_dataset = MagazineDataset(data_dir, pdf_files=best_val_files, transform=val_transform)
    best_val_loader = DataLoader(best_val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    model.load_state_dict(torch.load(output_model, map_location=device))
    generate_report(model, best_val_loader, device, logger)
    
    # Generate Validation PDF
    logger.info("Generating Validation PDF (validation_output.pdf)...")
    import fitz
    
    merged_doc = fitz.open()
    
    for val_pdf in best_val_files:
        # Infer and annotate
        # We need the corresponding label file
        basename = os.path.basename(val_pdf)
        # Extract ID: training_data_10.pdf -> 10
        import re
        match = re.search(r"training_data_(\d+)\.pdf", basename)
        if match:
            file_id = match.group(1)
            label_path = os.path.join(data_dir, f"training_{file_id}_labels.json")
            
            temp_pdf = f"temp_val_{file_id}.pdf"
            temp_json = f"temp_val_{file_id}.json"
            
            # Run inference
            classify_pdf(val_pdf, output_model, temp_json, temp_pdf, label_path)
            
            # Merge into main doc
            temp_doc = fitz.open(temp_pdf)
            merged_doc.insert_pdf(temp_doc)
            temp_doc.close()
            
            # Cleanup
            if os.path.exists(temp_pdf): os.remove(temp_pdf)
            if os.path.exists(temp_json): os.remove(temp_json)
            
    merged_doc.save("validation_output.pdf")
    merged_doc.close()
    logger.info("Validation PDF saved to validation_output.pdf")

def generate_report(model, val_loader, device, logger):
    model.eval()
    
    # Binary Confusion Matrix
    # TP: Pred=1, Act=1
    # TN: Pred=0, Act=0
    # FP: Pred=1, Act=0
    # FN: Pred=0, Act=1
    tp, tn, fp, fn = 0, 0, 0, 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            
            tp += ((preds == 1) & (labels == 1)).sum().item()
            tn += ((preds == 0) & (labels == 0)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()
                    
    # Print Report
    logger.info("\n" + "="*40)
    logger.info("BINARY CONFUSION MATRIX (Column Level)")
    logger.info("="*40)
    logger.info(f"True Positives (Ad correctly ID'd): {int(tp)}")
    logger.info(f"True Negatives (Text correctly ID'd): {int(tn)}")
    logger.info(f"False Positives (Text mistaken for Ad): {int(fp)}")
    logger.info(f"False Negatives (Ad mistaken for Text): {int(fn)}")
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    logger.info("-" * 20)
    logger.info(f"Precision: {precision:.2%}")
    logger.info(f"Recall:    {recall:.2%}")
    logger.info(f"F1 Score:  {f1:.2f}")
    logger.info("="*40 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="training_data")
    parser.add_argument("--output", default="resnet_model.pth")
    parser.add_argument("--epochs", type=int, default=50) # Default to 50 for early stopping room
    args = parser.parse_args()
    
    train_model(args.data_dir, args.output, args.epochs)
