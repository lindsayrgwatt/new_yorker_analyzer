from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import os
import json
import glob

app = Flask(__name__)
CORS(app)

INFERENCE_DIR = os.path.join(os.getcwd(), 'inference')

@app.route('/api/files', methods=['GET'])
def list_files():
    if not os.path.exists(INFERENCE_DIR):
        return jsonify([])
    
    # List all PDF files
    pdf_files = glob.glob(os.path.join(INFERENCE_DIR, "*.pdf"))
    files = []
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        # Check if corresponding label file exists
        label_filename = f"{os.path.splitext(filename)[0]}_labels.json"
        label_path = os.path.join(INFERENCE_DIR, label_filename)
        
        has_labels = os.path.exists(label_path)
        files.append({
            "filename": filename,
            "hasLabels": has_labels
        })
    
    # Sort alphabetically
    files.sort(key=lambda x: x['filename'])
    return jsonify(files)

@app.route('/api/pdfs/<path:filename>')
def serve_pdf(filename):
    return send_from_directory(INFERENCE_DIR, filename)

@app.route('/api/labels/<path:filename>', methods=['GET'])
def get_labels(filename):
    # filename is the PDF filename. We need to find the corresponding json.
    # Actually, the frontend might request the JSON filename directly or the PDF filename.
    # Let's assume the frontend requests the PDF filename and we derive the JSON path.
    
    if filename.endswith('.pdf'):
        json_filename = f"{os.path.splitext(filename)[0]}_labels.json"
    else:
        json_filename = filename

    return send_from_directory(INFERENCE_DIR, json_filename)

@app.route('/api/labels/<path:filename>', methods=['POST'])
def update_labels(filename):
    if filename.endswith('.pdf'):
        json_filename = f"{os.path.splitext(filename)[0]}_labels.json"
    else:
        json_filename = filename
        
    json_path = os.path.join(INFERENCE_DIR, json_filename)
    
    try:
        data = request.json
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001)
