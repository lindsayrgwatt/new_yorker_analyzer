import argparse
import json
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import fitz

from features import extract_features_for_page, get_feature_names

def load_labels(label_path):
    with open(label_path, 'r') as f:
        return json.load(f)

def encode_labels(label_dict):
    """Converts the dictionary of booleans to a list of 0/1."""
    # Order matters! Must match decoding.
    keys = ["isFullPageAd", "isFullPageText", "col1Ad", "col2Ad", "col3Ad", "col1Text", "col2Text", "col3Text"]
    return [1 if label_dict.get(k, False) else 0 for k in keys]

import glob
import re

def train(data_dir, model_output):
    print(f"Looking for training data in: {data_dir}")
    
    pdf_files = glob.glob(os.path.join(data_dir, "training_data_*.pdf"))
    print(f"Found {len(pdf_files)} PDF files.")
    
    X = []
    y = []
    
    # Collect all tasks first
    tasks = []
    print("Collecting pages to process...")
    for pdf_path in pdf_files:
        basename = os.path.basename(pdf_path)
        match = re.search(r"training_data_(\d+)\.pdf", basename)
        if not match:
            continue
        file_id = match.group(1)
        label_filename = f"training_{file_id}_labels.json"
        label_path = os.path.join(data_dir, label_filename)
        
        if not os.path.exists(label_path):
            continue
            
        labels = load_labels(label_path)
        # We need to pass the PDF path, not the doc object, to workers
        for page_str, label_data in labels.items():
            tasks.append((pdf_path, int(page_str), label_data))
            
    print(f"Found {len(tasks)} pages to process.")
    
    # Define worker function
    def process_page(task):
        pdf_path, page_num, label_data = task
        try:
            # Open doc inside worker
            doc = fitz.open(pdf_path)
            feats = extract_features_for_page(doc, page_num)
            doc.close()
            target = encode_labels(label_data)
            return feats, target
        except Exception as e:
            return None

    # Run in parallel
    print(f"Extracting features using {joblib.cpu_count()} cores...")
    results = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(process_page)(t) for t in tqdm(tasks)
    )
    
    # Filter None results
    for res in results:
        if res:
            X.append(res[0])
            y.append(res[1])

    X = np.array(X)
    y = np.array(y)
    
    if len(X) == 0:
        print("No training data found!")
        return

    print(f"Total Feature matrix shape: {X.shape}")
    print(f"Total Label matrix shape: {y.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Set Accuracy (Exact Match): {acc:.2%}")
    
    print("\nClassification Report:")
    target_names = ["isFullPageAd", "isFullPageText", "col1Ad", "col2Ad", "col3Ad", "col1Text", "col2Text", "col3Text"]
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    
    # Save model
    joblib.dump(clf, model_output)
    print(f"Model saved to {model_output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="training_data", help="Directory containing training PDFs and JSONs")
    parser.add_argument("--output", default="model.joblib")
    args = parser.parse_args()
    
    train(args.data_dir, args.output)
