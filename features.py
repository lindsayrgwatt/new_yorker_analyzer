import fitz
import numpy as np
import cv2
from PIL import Image
import io

def get_page_image_cv2(page, zoom=1.0):
    """Renders a PDF page to an OpenCV image."""
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img_data = pix.tobytes("png")
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img

def extract_visual_features(img_crop):
    """Extracts visual features from an image crop."""
    if img_crop is None or img_crop.size == 0:
        return [0.0] * 4

    # 1. Color Saturation (HSV)
    hsv = cv2.cvtColor(img_crop, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].mean()

    # 2. Brightness Variance (Contrast)
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    brightness_var = gray.std()

    # 3. Edge Density (Canny)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.count_nonzero(edges) / edges.size

    # 4. Unique Colors (Quantized to reduce noise)
    # Simple approximation: number of unique colors in a downscaled image
    small = cv2.resize(img_crop, (50, 50), interpolation=cv2.INTER_NEAREST)
    unique_colors = len(np.unique(small.reshape(-1, 3), axis=0))
    
    return [saturation, brightness_var, edge_density, unique_colors]

import pytesseract

def extract_structural_features(page, rect):
    """Extracts structural features from a specific rectangle on the page using OCR."""
    # Get image crop for the rect
    # We need to map the rect (PDF coords) to the image coords
    # This is a bit tricky since we need the image first.
    # Let's refactor: pass the full page image and the relative rect coords?
    # Or just re-render the crop? Re-rendering crop is cleaner.
    
    zoom = 2.0 # Higher zoom for better OCR
    mat = fitz.Matrix(zoom, zoom)
    clip = rect
    pix = page.get_pixmap(matrix=mat, clip=clip)
    img_data = pix.tobytes("png")
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None or img.size == 0:
        return [0, 0.0, 0.0, 0.0, 0.0, 0]

    # Preprocessing for OCR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Otsu's thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Run OCR
    # Output: dict with 'level', 'page_num', 'block_num', 'par_num', 'line_num', 'word_num', 'left', 'top', 'width', 'height', 'conf', 'text'
    try:
        data = pytesseract.image_to_data(thresh, output_type=pytesseract.Output.DICT)
    except Exception:
        # Fallback if OCR fails
        return [0, 0.0, 0.0, 0.0, 0.0, 0]
    
    text_len = 0
    text_area = 0.0
    font_sizes = []
    confidences = []
    
    n_boxes = len(data['level'])
    for i in range(n_boxes):
        text = data['text'][i].strip()
        if not text:
            continue
            
        text_len += len(text)
        
        # Bounding box info
        w = data['width'][i]
        h = data['height'][i]
        conf = int(data['conf'][i])
        
        if conf > 0: # Filter out -1 confidence
            confidences.append(conf)
            text_area += w * h
            font_sizes.append(h) # Height as proxy for font size
            
    rect_area = img.shape[0] * img.shape[1]
    if rect_area == 0:
        text_density = 0
    else:
        text_density = text_area / rect_area

    # Font stats
    if font_sizes:
        avg_font = np.mean(font_sizes)
        max_font = np.max(font_sizes)
        font_var = np.var(font_sizes)
    else:
        avg_font = 0
        max_font = 0
        font_var = 0
        
    # Link count (Still use PDF links as they might exist even in scans if added later, but likely 0)
    links = [l for l in page.get_links() if fitz.Rect(l["from"]).intersects(rect)]
    link_count = len(links)

    return [text_len, text_density, avg_font, max_font, font_var, link_count]

def extract_features_for_page(doc, page_num):
    """
    Extracts a complete feature vector for a page.
    Vector = [Global_Visual, Global_Structural, Col1_Visual, Col1_Structural, ..., Col3...]
    """
    page = doc.load_page(page_num)
    page_rect = page.rect
    width = page_rect.width
    height = page_rect.height
    
    # Define column rects (assuming 3 even columns)
    col_width = width / 3
    col1_rect = fitz.Rect(0, 0, col_width, height)
    col2_rect = fitz.Rect(col_width, 0, col_width * 2, height)
    col3_rect = fitz.Rect(col_width * 2, 0, width, height)
    
    rects = [page_rect, col1_rect, col2_rect, col3_rect]
    
    # Get full page image for visual features
    full_img = get_page_image_cv2(page, zoom=0.5) # Lower zoom for speed
    img_h, img_w = full_img.shape[:2]
    
    features = []
    
    for i, rect in enumerate(rects):
        # Structural
        struct_feats = extract_structural_features(page, rect)
        features.extend(struct_feats)
        
        # Visual
        # Crop image to rect
        # Map PDF coords to Image coords
        x0 = int((rect.x0 / width) * img_w)
        y0 = int((rect.y0 / height) * img_h)
        x1 = int((rect.x1 / width) * img_w)
        y1 = int((rect.y1 / height) * img_h)
        
        crop = full_img[y0:y1, x0:x1]
        vis_feats = extract_visual_features(crop)
        features.extend(vis_feats)
        
    return features

def get_feature_names():
    """Returns a list of feature names for the vector."""
    regions = ["Global", "Col1", "Col2", "Col3"]
    struct_names = ["TextLen", "TextDensity", "AvgFont", "MaxFont", "FontVar", "LinkCount"]
    vis_names = ["Saturation", "BrightnessVar", "EdgeDensity", "UniqueColors"]
    
    names = []
    for r in regions:
        for n in struct_names:
            names.append(f"{r}_{n}")
        for n in vis_names:
            names.append(f"{r}_{n}")
            
    return names
