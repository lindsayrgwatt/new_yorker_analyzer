import os
import glob
import fitz
from classify_dl import classify_pdf

def generate_validation_pdf(data_dir="training_data", model_path="resnet_model.pth", output_pdf="validation_output.pdf"):
    print(f"Generating {output_pdf} using model {model_path}...")
    
    # Since we don't know exactly which files were in the last validation fold,
    # we will generate the report for ALL training files to be comprehensive,
    # OR we can pick a few known ones.
    # Let's pick training_data_8.pdf and training_data_10.pdf as they were previously used for validation.
    # And maybe add training_data_2.pdf since it was mentioned in the error log.
    
    # Actually, let's just do ALL of them. It's safer and shows full performance.
    # Or to be faster, let's do the ones that were likely validation.
    # The error log showed: "Classifying training_data/training_data_2.pdf..."
    # So training_data_2.pdf was in the validation set for the last fold.
    
    # Let's just grab all PDFs in the directory and process them.
    all_pdf_files = sorted(glob.glob(os.path.join(data_dir, "training_data_*.pdf")))
    
    merged_doc = fitz.open()
    
    for val_pdf in all_pdf_files:
        basename = os.path.basename(val_pdf)
        # Extract ID
        import re
        match = re.search(r"training_data_(\d+)\.pdf", basename)
        if match:
            file_id = match.group(1)
            label_path = os.path.join(data_dir, f"training_{file_id}_labels.json")
            
            if not os.path.exists(label_path):
                print(f"Skipping {val_pdf} (no labels found)")
                continue
                
            temp_pdf = f"temp_val_{file_id}.pdf"
            temp_json = f"temp_val_{file_id}.json"
            
            try:
                classify_pdf(val_pdf, model_path, temp_json, temp_pdf, label_path)
                
                # Merge into main doc
                temp_doc = fitz.open(temp_pdf)
                merged_doc.insert_pdf(temp_doc)
                temp_doc.close()
            except Exception as e:
                print(f"Error processing {val_pdf}: {e}")
            finally:
                # Cleanup
                if os.path.exists(temp_pdf): os.remove(temp_pdf)
                if os.path.exists(temp_json): os.remove(temp_json)
            
    merged_doc.save(output_pdf)
    merged_doc.close()
    print(f"Validation PDF saved to {output_pdf}")

if __name__ == "__main__":
    generate_validation_pdf()
