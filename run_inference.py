import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import fitz
import io
import json
import os
import glob
from tqdm import tqdm

def load_model(model_path, device):
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 1) # 1 output (Binary)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Error: Model not found at {model_path}")
        exit(1)
        
    model = model.to(device)
    model.eval()
    return model

def get_page_image(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(1.0, 1.0))
    img_data = pix.tobytes("png")
    img = Image.open(io.BytesIO(img_data)).convert("RGB")
    return img

def process_pdf(pdf_path, model, device, transform):
    doc = fitz.open(pdf_path)
    results = {}
    
    # Iterate pages, skipping the first one (index 0)
    for page_num in range(1, len(doc)):
        page = doc[page_num]
        
        # Render high-res for cropping (matching training/classify logic)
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
                
            # 1 = Ad, 0 = Text
            preds.append(1 if prob > 0.5 else 0)
            
        # Store result: page_num (1-based index) -> [col1, col2, col3]
        # Since we are iterating 0-based index `page_num`, the actual page number is page_num + 1
        results[page_num + 1] = preds
        
    doc.close()
    return results

def main():
    inference_dir = "inference"
    model_path = "resnet_model.pth"
    
    if not os.path.exists(inference_dir):
        print(f"Directory '{inference_dir}' not found.")
        return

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
    transform = transforms.Compose([
        transforms.Resize((512, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Find PDFs
    pdf_files = glob.glob(os.path.join(inference_dir, "*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in {inference_dir}")

    for pdf_path in tqdm(pdf_files):
        filename = os.path.basename(pdf_path)
        print(f"Processing {filename}...")
        
        try:
            labels = process_pdf(pdf_path, model, device, transform)
            
            # Save JSON
            output_filename = f"{os.path.splitext(filename)[0]}_labels.json"
            output_path = os.path.join(inference_dir, output_filename)
            
            with open(output_path, 'w') as f:
                json.dump(labels, f, indent=2)
                
            print(f"Saved labels to {output_path}")
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
