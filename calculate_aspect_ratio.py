import glob
import fitz
import os
import numpy as np

def calculate_stats(data_dir):
    pdf_files = glob.glob(os.path.join(data_dir, "training_data_*.pdf"))
    
    widths = []
    heights = []
    ratios = []
    
    print(f"Analyzing {len(pdf_files)} PDFs...")
    
    for pdf_path in pdf_files:
        try:
            doc = fitz.open(pdf_path)
            # Sample first few pages to be fast
            for i in range(min(5, len(doc))):
                page = doc[i]
                w, h = page.rect.width, page.rect.height
                widths.append(w)
                heights.append(h)
                ratios.append(w / h)
            doc.close()
        except Exception as e:
            print(f"Error reading {pdf_path}: {e}")
            
    if not widths:
        print("No data found.")
        return

    avg_w = np.mean(widths)
    avg_h = np.mean(heights)
    avg_ratio = np.mean(ratios)
    
    print(f"Average Width: {avg_w:.2f}")
    print(f"Average Height: {avg_h:.2f}")
    print(f"Average Aspect Ratio (W/H): {avg_ratio:.4f}")
    
    # Suggest dimensions based on 512 height
    target_h = 512
    target_w = int(target_h * avg_ratio)
    # Ensure divisible by 32 for standard CNNs (though ResNet handles others, it's good practice)
    target_w = (target_w // 32) * 32
    
    print(f"Suggested Dimensions (keeping H=512): {target_w}x{target_h}")

if __name__ == "__main__":
    calculate_stats("training_data")
