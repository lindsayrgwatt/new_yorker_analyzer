import argparse
import json
import os
import random
import shutil
import sys
from typing import Dict, List, Optional

import fitz
import joblib
import numpy as np
from tqdm import tqdm

from features import extract_features_for_page

# Configuration
MODEL_PATH = "model.joblib"

def decode_labels(pred_array):
    """Converts prediction array back to dictionary."""
    keys = ["isFullPageAd", "isFullPageText", "col1Ad", "col2Ad", "col3Ad", "col1Text", "col2Text", "col3Text"]
    return {k: bool(v) for k, v in zip(keys, pred_array)}

def classify_page_ml(doc, page_num, model):
    """Extracts features and predicts using the loaded model."""
    try:
        feats = extract_features_for_page(doc, page_num)
        # Reshape for single sample
        feats_reshaped = np.array(feats).reshape(1, -1)
        pred = model.predict(feats_reshaped)[0]
        return decode_labels(pred)
    except Exception as e:
        print(f"Error classifying page {page_num}: {e}")
        return None

def load_labels(label_path: str) -> Dict[str, Dict]:
    """Loads ground truth labels from a JSON file."""
    if not os.path.exists(label_path):
        print(f"Warning: Label file {label_path} not found. Running in inference-only mode (no accuracy stats).")
        return {}
    with open(label_path, 'r') as f:
        return json.load(f)

def draw_labels_on_pdf(doc: fitz.Document, page_num: int, labels: Dict):
    """Draws classification labels on the PDF page for debugging."""
    page = doc.load_page(page_num)
    rect = page.rect
    
    # Define styles
    overlay_color = (0, 0, 1) # Blue
    text_color = (1, 0, 0) # Red
    fontsize = 24
    
    # Create a text block
    text = "Labels:\n"
    for key, value in labels.items():
        if value:
            text += f"- {key}\n"
            
    # Draw a semi-transparent box
    shape = page.new_shape()
    box_width = 300
    box_height = 200
    box_rect = fitz.Rect(50, 50, 50 + box_width, 50 + box_height)
    
    shape.draw_rect(box_rect)
    shape.finish(color=None, fill=(1, 1, 1), fill_opacity=0.7)
    shape.commit()
    
    # Insert text
    page.insert_text((60, 80), text, fontsize=fontsize, color=text_color)

def calculate_accuracy(predictions: Dict[str, Dict], ground_truth: Dict[str, Dict]) -> Dict[str, float]:
    """Calculates accuracy metrics."""
    correct_pages = 0
    total_pages = 0
    
    for page_str, pred_labels in predictions.items():
        if page_str in ground_truth:
            total_pages += 1
            # Compare all keys
            gt_labels = ground_truth[page_str]
            match = True
            for k in gt_labels:
                # Handle potential missing keys in prediction by defaulting to False
                if gt_labels.get(k) != pred_labels.get(k, False):
                    match = False
                    break
            if match:
                correct_pages += 1
                
    if total_pages == 0:
        return {"accuracy": 0.0, "total_evaluated": 0}
        
    return {
        "accuracy": correct_pages / total_pages,
        "total_evaluated": total_pages
    }

def main():
    parser = argparse.ArgumentParser(description="Classify magazine PDF pages.")
    parser.add_argument("--pdf", default="training.pdf", help="Path to the input PDF")
    parser.add_argument("--labels", default="training_labels.json", help="Path to the ground truth labels")
    parser.add_argument("--output_json", default="output_labels.json", help="Path to output JSON")
    parser.add_argument("--output_pdf", default="annotated_output.pdf", help="Path to output annotated PDF")
    parser.add_argument("--model", default="model.joblib", help="Path to trained model")
    parser.add_argument("--limit", type=int, help="Limit number of pages to process (for testing)")
    parser.add_argument("--holdout_ratio", type=float, default=0.2, help="Ratio of pages to use for testing")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.pdf):
        print(f"Error: PDF file '{args.pdf}' not found.")
        return

    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found. Please run train_model.py first.")
        return

    print(f"Loading model: {args.model}")
    model = joblib.load(args.model)

    # Optimization for large files: Copy input to output first, then modify in-place
    print(f"Copying {args.pdf} to {args.output_pdf}...")
    shutil.copy(args.pdf, args.output_pdf)
    
    print(f"Opening PDF: {args.output_pdf}")
    doc = fitz.open(args.output_pdf)
    total_pages = len(doc)
    
    ground_truth = load_labels(args.labels)
    
    # Determine holdout set (same logic as before for consistency)
    all_page_indices = list(range(total_pages))
    random.seed(42)
    random.shuffle(all_page_indices)
    
    split_idx = int(total_pages * (1 - args.holdout_ratio))
    test_indices = all_page_indices[split_idx:]
    
    pages_to_process = all_page_indices
    if args.limit:
        pages_to_process = pages_to_process[:args.limit]
        
    predictions = {}
    
    print("Starting classification...")
    for page_num in tqdm(pages_to_process):
        # Classify using ML
        result = classify_page_ml(doc, page_num, model)
        
        if result:
            predictions[str(page_num)] = result
            draw_labels_on_pdf(doc, page_num, result)
        else:
            print(f"Failed to classify page {page_num}")

    # Save JSON
    with open(args.output_json, 'w') as f:
        json.dump(predictions, f, indent=2)
    print(f"Saved predictions to {args.output_json}")
    
    # Save PDF Incrementally
    doc.save(doc.name, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
    print(f"Saved annotated PDF to {args.output_pdf} (Incremental Save)")
    
    # Report Accuracy
    if ground_truth:
        test_predictions = {str(p): predictions[str(p)] for p in test_indices if str(p) in predictions}
        stats = calculate_accuracy(test_predictions, ground_truth)
        print("\nAccuracy Statistics (Holdout Set - 20%):")
        print(f"Accuracy: {stats['accuracy']:.2%}")
        print(f"Evaluated Pages: {stats['total_evaluated']}")
    else:
        print("\nNo ground truth labels provided. Skipping accuracy calculation.")

if __name__ == "__main__":
    main()

