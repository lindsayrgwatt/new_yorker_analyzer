import argparse
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import fitz
import io
import json
import os
from tqdm import tqdm
import shutil

def load_model(model_path, device):
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 3) # 3 outputs
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

def get_page_image(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(1.0, 1.0))
    img_data = pix.tobytes("png")
    img = Image.open(io.BytesIO(img_data)).convert("RGB")
    return img

def draw_labels_on_pdf(doc, page_num, labels):
    page = doc[page_num]
    
    # Define label positions (approximate for visualization)
    # Global labels at top
    # Column labels at respective columns
    
    red = (1, 0, 0)
    blue = (0, 0, 1)
    fontsize = 12
    
    y_pos = 20
    
    if labels["isFullPageAd"]:
        page.insert_text((20, y_pos), "FULL PAGE AD", color=red, fontsize=fontsize*2)
        y_pos += 30
    if labels["isFullPageText"]:
        page.insert_text((20, y_pos), "FULL PAGE TEXT", color=blue, fontsize=fontsize*2)
        y_pos += 30
        
    # Columns
    width = page.rect.width
    col_w = width / 3
    
    if labels["col1Ad"]:
        page.draw_rect(fitz.Rect(0, 0, col_w, page.rect.height), color=red, width=2, fill_opacity=0.1)
        page.insert_text((10, y_pos), "AD", color=red, fontsize=fontsize)
    if labels["col1Text"]:
        page.insert_text((10, y_pos+15), "TEXT", color=blue, fontsize=fontsize)
        
    if labels["col2Ad"]:
        page.draw_rect(fitz.Rect(col_w, 0, col_w*2, page.rect.height), color=red, width=2, fill_opacity=0.1)
        page.insert_text((col_w+10, y_pos), "AD", color=red, fontsize=fontsize)
    if labels["col2Text"]:
        page.insert_text((col_w+10, y_pos+15), "TEXT", color=blue, fontsize=fontsize)

    if labels["col3Ad"]:
        page.draw_rect(fitz.Rect(col_w*2, 0, width, page.rect.height), color=red, width=2, fill_opacity=0.1)
        page.insert_text((col_w*2+10, y_pos), "AD", color=red, fontsize=fontsize)
    if labels["col3Text"]:
        page.insert_text((col_w*2+10, y_pos+15), "TEXT", color=blue, fontsize=fontsize)

def classify_pdf(pdf_path, model_path, output_json, output_pdf):
    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    print(f"Using device: {device}")
    
    # Load Model
    model = load_model(model_path, device)
    
    # Transform
    # Resize to (Height, Width) = (512, 352)
    transform = transforms.Compose([
        transforms.Resize((512, 352)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Process PDF
    # Copy for incremental save
    shutil.copy(pdf_path, output_pdf)
    doc = fitz.open(output_pdf)
    
    results = {}
    
    print(f"Classifying {pdf_path}...")
    for page_num in tqdm(range(len(doc))):
        page = doc[page_num]
        img = get_page_image(page)
        input_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.sigmoid(outputs).squeeze().cpu().numpy()
            
        # Threshold
        # preds = [Col1, Col2, Col3] (1=Ad, 0=Text)
        preds = (probs > 0.5).astype(int)
        
        # Reconstruct full 8-key dictionary
        # [1, 1, 1] -> Full Page Ad
        # [0, 0, 0] -> Full Page Text
        
        is_full_ad = (sum(preds) == 3)
        is_full_text = (sum(preds) == 0)
        
        label_dict = {
            "isFullPageAd": bool(is_full_ad),
            "isFullPageText": bool(is_full_text),
            "col1Ad": bool(preds[0]),
            "col2Ad": bool(preds[1]),
            "col3Ad": bool(preds[2]),
            "col1Text": not bool(preds[0]),
            "col2Text": not bool(preds[1]),
            "col3Text": not bool(preds[2])
        }
        
        # Use 1-based indexing for output to match training data format
        results[str(page_num + 1)] = label_dict
        
        # Annotate
        draw_labels_on_pdf(doc, page_num, label_dict)
        
        # Incremental save every 10 pages to be safe
        if page_num % 10 == 0:
             doc.save(doc.name, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
             
    # Final save
    doc.save(doc.name, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
    doc.close()
    
    # Save JSON
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"Done! Results saved to {output_json} and {output_pdf}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--model", default="resnet_model.pth")
    parser.add_argument("--output_json", default="output_labels.json")
    parser.add_argument("--output_pdf", default="annotated_output.pdf")
    args = parser.parse_args()
    
    classify_pdf(args.pdf, args.model, args.output_json, args.output_pdf)
