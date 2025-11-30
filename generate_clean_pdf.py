import fitz
import os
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
    Searches for angles between -15 and +15 degrees.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Use Otsu's thresholding to get binary image
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    def get_score(angle):
        # Rotate
        h, w = thresh.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        # Use Nearest Neighbor for speed during search
        rotated = cv2.warpAffine(thresh, M, (w, h), flags=cv2.INTER_NEAREST)
        
        # Horizontal projection
        hist = np.sum(rotated, axis=1)
        # Variance is high when lines are aligned (peaks and valleys)
        return np.var(hist)
    
    # Search range: -15 to +15 degrees
    # Step size 0.5 degrees
    angles = np.arange(-5, 5.5, 0.5)
    scores = [get_score(a) for a in angles]
    best_angle = angles[np.argmax(scores)]
    
    # Only correct if angle is significant
    if abs(best_angle) > 0.1:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
        # Use Cubic interpolation for final rotation
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
        
    return image

def process_pdf(pdf_path, output_path):
    doc = fitz.open(pdf_path)
    out_doc = fitz.open()
    
    # Iterate through all pages
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # Render page to image at high resolution (2.0 zoom = 144 dpi)
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
        img_data = pix.tobytes("png")
        pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
        cv_img = np.array(pil_img)
        cv_img = cv_img[:, :, ::-1].copy() # RGB to BGR
        
        # Deskew
        deskewed_cv = deskew_image(cv_img)
        
        # Convert back to PIL
        deskewed_pil = Image.fromarray(cv2.cvtColor(deskewed_cv, cv2.COLOR_BGR2RGB))
        
        # Save to bytes
        img_byte_arr = io.BytesIO()
        deskewed_pil.save(img_byte_arr, format='JPEG', quality=90)
        img_bytes = img_byte_arr.getvalue()
        
        # Create new PDF page
        # Scale back down to original size (roughly)
        # 2.0 zoom means we scale by 0.5
        page_w = deskewed_pil.width
        page_h = deskewed_pil.height
        scale = 0.5
        
        rect = fitz.Rect(0, 0, page_w * scale, page_h * scale)
        new_page = out_doc.new_page(width=rect.width, height=rect.height)
        new_page.insert_image(rect, stream=img_bytes)
        
    out_doc.save(output_path)
    out_doc.close()
    doc.close()

def main():
    inference_dir = "inference"
    output_dir = "output"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    pdf_files = glob.glob(os.path.join(inference_dir, "*.pdf"))
    
    for pdf_path in tqdm(pdf_files):
        filename = os.path.basename(pdf_path)
        output_path = os.path.join(output_dir, filename)
        
        try:
            process_pdf(pdf_path, output_path)
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
