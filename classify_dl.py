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
    model.fc = nn.Linear(num_ftrs, 1) # 1 output (Binary)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

def get_page_image(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(1.0, 1.0))
    img_data = pix.tobytes("png")
    img = Image.open(io.BytesIO(img_data)).convert("RGB")
    return img

def draw_labels_on_pdf(doc, page_num, pred_labels, actual_labels=None):
    page = doc[page_num]
    
    # Colors
    color_pred = (0, 0, 1) # Blue
    color_actual = (0, 0.5, 0) # Green
    color_mismatch = (1, 0, 0) # Red
    
    fontsize = 10
    y_pos = 20
    
    # Helper to draw text
    def draw_text(text, x, y, color, fontsize=fontsize):
        page.insert_text((x, y), text, color=color, fontsize=fontsize)

    # Global Labels
    # Predict
    pred_text = []
    if pred_labels["isFullPageAd"]: pred_text.append("FULL PAGE AD")
    if pred_labels["isFullPageText"]: pred_text.append("FULL PAGE TEXT")
    if pred_text:
        draw_text(f"PRED: {', '.join(pred_text)}", 20, y_pos, color_pred, fontsize=12)
        y_pos += 15
        
    # Actual
    if actual_labels:
        act_text = []
        if actual_labels.get("isFullPageAd"): act_text.append("FULL PAGE AD")
        if actual_labels.get("isFullPageText"): act_text.append("FULL PAGE TEXT")
        if act_text:
            draw_text(f"ACTUAL: {', '.join(act_text)}", 20, y_pos, color_actual, fontsize=12)
        y_pos += 25
    else:
        y_pos += 10

    # Columns
    width = page.rect.width
    col_w = width / 3
    
    for i in range(1, 4):
        x_base = (i-1) * col_w + 5
        y_col = y_pos
        
        # Pred
        is_ad_pred = pred_labels[f"col{i}Ad"]
        p_txt = "AD" if is_ad_pred else "TEXT"
        draw_text(f"P: {p_txt}", x_base, y_col, color_pred)
        
        # Actual
        if actual_labels:
            # If it's a full page ad, all columns are ads
            is_full_ad_act = actual_labels.get("isFullPageAd", False)
            is_ad_act = actual_labels.get(f"col{i}Ad", False) or is_full_ad_act
            
            a_txt = "AD" if is_ad_act else "TEXT"
            
            # Highlight mismatch
            col = color_actual if is_ad_pred == is_ad_act else color_mismatch
            draw_text(f"A: {a_txt}", x_base, y_col + 12, col)
            
            # Draw box if Ad (Predicted)
            if is_ad_pred:
                 page.draw_rect(fitz.Rect((i-1)*col_w, 0, i*col_w, page.rect.height), color=color_pred, width=1, fill_opacity=0.05)

def classify_pdf(pdf_path, model_path, output_json, output_pdf, labels_path=None):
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
    
    # Load Actual Labels if provided
    actual_data = {}
    if labels_path and os.path.exists(labels_path):
        with open(labels_path, 'r') as f:
            actual_data = json.load(f)
        print(f"Loaded actual labels from {labels_path}")
    
    # Transform
    # Resize to (Height, Width) = (512, 128)
    transform = transforms.Compose([
        transforms.Resize((512, 128)),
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
        
        # Render high-res for cropping
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
        img_data = pix.tobytes("png")
        full_img = Image.open(io.BytesIO(img_data)).convert("RGB")
        
        width, height = full_img.size
        col_width = width // 3
        
        preds = []
        
        # Process each column
        for i in range(3):
            left = i * col_width
            right = left + col_width
            if i == 2: right = width
            
            col_img = full_img.crop((left, 0, right, height))
            
            input_tensor = transform(col_img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(input_tensor)
                prob = torch.sigmoid(output).item()
                
            preds.append(1 if prob > 0.5 else 0)
            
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
        
        # Get actual labels for this page (JSON is 1-based)
        page_actual = actual_data.get(str(page_num + 1))
        
        # Annotate
        draw_labels_on_pdf(doc, page_num, label_dict, page_actual)
        
        # Incremental save every 10 pages to be safe
        if page_num % 10 == 0:
             try:
                 doc.save(doc.name, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
             except Exception:
                 pass # Skip intermediate save if it fails
             
    # Final save
    try:
        doc.save(doc.name, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
    except Exception:
        # Fallback to full save via temp file
        temp_name = output_pdf + ".tmp"
        doc.save(temp_name)
        doc.close()
        shutil.move(temp_name, output_pdf)
        return
        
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
    parser.add_argument("--labels", help="Path to ground truth JSON labels")
    args = parser.parse_args()
    
    classify_pdf(args.pdf, args.model, args.output_json, args.output_pdf, args.labels)
