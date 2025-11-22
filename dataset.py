import os
import json
import glob
import re
import fitz
import torch
from torch.utils.data import Dataset
from PIL import Image
import io
import numpy as np

import logging

class MagazineDataset(Dataset):
    def __init__(self, data_dir, pdf_files=None, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        self.logger = logging.getLogger(__name__)
        
        # Find all PDFs if not provided
        if pdf_files is None:
            pdf_files = glob.glob(os.path.join(data_dir, "training_data_*.pdf"))
        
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
                
            # Load labels
            with open(label_path, 'r') as f:
                labels = json.load(f)
                
            # Validate page numbers
            try:
                doc = fitz.open(pdf_path)
                num_pages = len(doc)
                doc.close()
            except Exception as e:
                self.logger.error(f"Error opening {pdf_path}: {e}")
                continue

            # Add each page as a sample
            # Note: We don't keep the doc open, we'll open it on demand
            for page_str, label_data in labels.items():
                # JSON labels are likely 1-based (1..50), but PyMuPDF is 0-based (0..49)
                # We subtract 1 to align them.
                page_num = int(page_str) - 1
                
                if page_num < 0:
                     self.logger.warning(f"Skipping invalid page number {page_str} in {basename}")
                     continue

                if page_num >= num_pages:
                    self.logger.warning(f"Skipping page {page_str} (index {page_num}) in {basename} (max index {num_pages-1})")
                    continue
                    
                self.samples.append({
                    "pdf_path": pdf_path,
                    "page_num": page_num,
                    "labels": self._encode_labels(label_data, pdf_path, page_num)
                })
                
    def _encode_labels(self, label_dict, pdf_path, page_num):
        # Target: [Col1, Col2, Col3] where 1=Ad, 0=Text
        
        # Initialize as Text (0, 0, 0)
        target = [0.0, 0.0, 0.0]
        
        # Check for impossible states
        is_full_ad = label_dict.get("isFullPageAd", False)
        is_full_text = label_dict.get("isFullPageText", False)
        
        if is_full_ad and is_full_text:
            self.logger.warning(f"Impossible State in {os.path.basename(pdf_path)} p{page_num}: Full Page Ad AND Full Page Text")
            
        # Column conflicts
        for i in range(1, 4):
            ad_key = f"col{i}Ad"
            text_key = f"col{i}Text"
            if label_dict.get(ad_key, False) and label_dict.get(text_key, False):
                self.logger.warning(f"Impossible State in {os.path.basename(pdf_path)} p{page_num}: Col {i} is both Ad and Text")

        # Map to 3 outputs
        if is_full_ad:
            target = [1.0, 1.0, 1.0]
        elif is_full_text:
            target = [0.0, 0.0, 0.0]
        else:
            # Column level
            for i in range(1, 4):
                if label_dict.get(f"col{i}Ad", False):
                    target[i-1] = 1.0
                # We assume if not Ad, it's Text (0.0)
                
        return target

    def __len__(self):
        # 3 columns per page sample
        return len(self.samples) * 3

    def __getitem__(self, idx):
        # Map linear index to (sample_idx, col_idx)
        sample_idx = idx // 3
        col_idx = idx % 3
        
        sample = self.samples[sample_idx]
        
        # Open PDF and render page
        doc = fitz.open(sample["pdf_path"])
        page = doc.load_page(sample["page_num"])
        
        # Render to image (RGB)
        # Use higher resolution to ensure column crops are high quality
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
        doc.close()
        
        # Crop the specific column
        width, height = img.size
        col_width = width // 3
        
        left = col_idx * col_width
        right = left + col_width
        # Ensure the last column goes to the edge
        if col_idx == 2:
            right = width
            
        col_img = img.crop((left, 0, right, height))
        
        if self.transform:
            col_img = self.transform(col_img)
            
        # Get the label for this specific column
        # sample["labels"] is [c1, c2, c3]
        label = sample["labels"][col_idx]
            
        return col_img, torch.tensor(label, dtype=torch.float)
