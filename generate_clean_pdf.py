import fitz
import os
import json
import cv2
import numpy as np
from PIL import Image
import io
from tqdm import tqdm
import glob

def deskew_image(image):
    """
    Deskew image by maximizing the variance of the horizontal projection profile.
    This aligns text lines horizontally.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    def get_score(angle):
        # Rotate
        h, w = thresh.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(thresh, M, (w, h), flags=cv2.INTER_NEAREST)
        
        # Horizontal projection
        hist = np.sum(rotated, axis=1)
        # Variance is high when lines are aligned (peaks and valleys)
        return np.var(hist)
    
    # Search range: -5 to +5 degrees
    angles = np.arange(-5, 6, 0.5)
    scores = [get_score(a) for a in angles]
    best_angle = angles[np.argmax(scores)]
    
    if abs(best_angle) > 0.1:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
        
    return image

def get_column_boundaries(image, num_columns=3):
    """
    Detect column boundaries using morphological operations and contours.
    Robust to skew.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Adaptive Thresholding to handle shadows/gradients (e.g. in the gutter)
    # Block size 21, C=10 are typical starting points for text
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 21, 10)

    # Mask the edges (gutter/margins) to remove shadow noise
    # Set left and right 5% to black (background)
    h, w = thresh.shape
    mask_w = int(w * 0.05)
    thresh[:, :mask_w] = 0
    thresh[:, -mask_w:] = 0
    
    # Dilate vertically to merge text lines into blocks
    # Kernel: narrow width (to keep columns separate), tall height (to merge lines)
    h, w = image.shape[:2]
    # Reduce width to 2 to prevent merging close columns
    kernel_width = 2 
    kernel_height = max(10, int(h * 0.02)) # e.g. 20-30 pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, kernel_height))
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours
    min_area = (w * h) * 0.01 # 1% of page area
    valid_contours = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if (cw * ch) > min_area and ch > (h * 0.1): # Must be somewhat tall
            valid_contours.append((x, x + cw))
            
    # Sort by x
    valid_contours.sort(key=lambda x: x[0])
    
    # Merge overlapping or close contours
    if not valid_contours:
        col_w = w // 3
        return [(0, col_w), (col_w, 2*col_w), (2*col_w, w)]
        
    merged = []
    curr_x1, curr_x2 = valid_contours[0]
    
    for i in range(1, len(valid_contours)):
        next_x1, next_x2 = valid_contours[i]
        # If gap is small, merge
        if next_x1 - curr_x2 < (w * 0.05): # 5% width gap tolerance
            curr_x2 = max(curr_x2, next_x2)
            curr_x1 = min(curr_x1, next_x1)
        else:
            merged.append((curr_x1, curr_x2))
            curr_x1, curr_x2 = next_x1, next_x2
    merged.append((curr_x1, curr_x2))
    
    # Add padding
    padding = 30
    padded = []
    for x1, x2 in merged:
        padded.append((max(0, x1 - padding), min(w, x2 + padding)))
        
    # If we have > 3, take the 3 largest? Or just return all and let mapping handle it?
    # The mapping logic expects index i to map to column i.
    # If we detected 4 columns but only have 3 labels, we might have an issue.
    # But usually we want to force 3 columns if possible.
    
    # Fallback: If we found NO contours, return geometric 1/3s to avoid empty return
    if not padded:
         col_w = w // 3
         return [(0, col_w), (col_w, 2*col_w), (2*col_w, w)]
         
    # Trust the detected contours (even if != 3)
    return padded

def process_pdf(pdf_path, labels_path, output_path):
    doc = fitz.open(pdf_path)
    out_doc = fitz.open()
    
    with open(labels_path, 'r') as f:
        labels = json.load(f)
        
    # Page 1: Always copy
    out_doc.insert_pdf(doc, from_page=0, to_page=0)
    
    # Buffer stores tuples: (image, column_span)
    region_buffer = [] 
    current_span_sum = 0
    
    # Iterate from page 2 (index 1)
    for page_num in range(1, len(doc)):
        page = doc[page_num]
        
        key = str(page_num + 1)
        page_labels = labels.get(key, [0, 0, 0]) 
        
        # Case 1: All Text [0, 0, 0]
        if all(l == 0 for l in page_labels):
            # Flush buffer first
            flush_buffer(out_doc, region_buffer)
            region_buffer = []
            current_span_sum = 0
            
            # Copy full page
            out_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)
            continue
            
        # Case 2: All Ads [1, 1, 1]
        if all(l == 1 for l in page_labels):
            continue # Skip
            
        # Case 3: Mixed
        # Render page to image
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0)) # High res
        img_data = pix.tobytes("png")
        pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
        cv_img = np.array(pil_img)
        cv_img = cv_img[:, :, ::-1].copy() # RGB to BGR
        
        # Deskew
        cv_img = deskew_image(cv_img)
        
        # Detect Columns
        h, w = cv_img.shape[:2]
        boundaries = get_column_boundaries(cv_img)
        
        # If we didn't get 3 boundaries, force 1/3 splits
        if len(boundaries) != 3:
             col_w = w // 3
             boundaries = [(0, col_w), (col_w, 2*col_w), (2*col_w, w)]
             
        # Identify contiguous text regions
        # e.g. [0, 0, 1] -> region 1 (cols 0-1), span 2
        # e.g. [0, 1, 0] -> region 1 (col 0), span 1; region 2 (col 2), span 1
        
        i = 0
        while i < 3:
            if page_labels[i] == 0: # Start of text block
                start_col = i
                end_col = i
                
                # Look ahead
                while end_col + 1 < 3 and page_labels[end_col + 1] == 0:
                    end_col += 1
                
                # Extract merged region
                # Start x is start of start_col
                # End x is end of end_col
                if start_col < len(boundaries) and end_col < len(boundaries):
                    x1 = boundaries[start_col][0]
                    x2 = boundaries[end_col][1]
                    
                    region_crop = cv_img[0:h, x1:x2]
                    region_pil = Image.fromarray(cv2.cvtColor(region_crop, cv2.COLOR_BGR2RGB))
                    
                    span = end_col - start_col + 1
                    
                    # Check if fits in buffer
                    if current_span_sum + span > 3:
                        create_page_from_regions(out_doc, region_buffer)
                        region_buffer = []
                        current_span_sum = 0
                        
                    region_buffer.append((region_pil, span))
                    current_span_sum += span
                
                i = end_col + 1
            else:
                i += 1
            
    # Final flush
    if region_buffer:
        create_page_from_regions(out_doc, region_buffer)
        
    out_doc.save(output_path)
    out_doc.close()
    doc.close()

def flush_buffer(out_doc, buffer):
    if buffer:
        create_page_from_regions(out_doc, buffer)

def create_page_from_regions(out_doc, regions):
    """
    Create a new PDF page and paste the regions side-by-side.
    regions: list of (image, span) tuples
    """
    if not regions: return

    # Find max height
    max_h = max(r[0].height for r in regions)
    total_w = sum(r[0].width for r in regions)
    
    # Add some padding
    padding = 20
    page_w = total_w + (len(regions) + 1) * padding
    page_h = max_h + 2 * padding
    
    # Create blank image
    canvas = Image.new("RGB", (page_w, page_h), (255, 255, 255))
    
    current_x = padding
    for region, span in regions:
        canvas.paste(region, (current_x, padding))
        current_x += region.width + padding
        
    # Save to bytes
    img_byte_arr = io.BytesIO()
    canvas.save(img_byte_arr, format='JPEG')
    img_bytes = img_byte_arr.getvalue()
    
    scale = 0.5
    rect = fitz.Rect(0, 0, page_w * scale, page_h * scale)
    page = out_doc.new_page(width=rect.width, height=rect.height)
    page.insert_image(rect, stream=img_bytes)

def main():
    inference_dir = "inference"
    output_dir = "output"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    pdf_files = glob.glob(os.path.join(inference_dir, "*.pdf"))
    
    for pdf_path in tqdm(pdf_files):
        filename = os.path.basename(pdf_path)
        label_filename = f"{os.path.splitext(filename)[0]}_labels.json"
        label_path = os.path.join(inference_dir, label_filename)
        
        if not os.path.exists(label_path):
            print(f"Skipping {filename}: No labels found.")
            continue
            
        output_path = os.path.join(output_dir, filename)
        
        try:
            process_pdf(pdf_path, label_path, output_path)
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
