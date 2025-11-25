import React, { useState } from 'react';
import { Upload, Download, FileText } from 'lucide-react';
import PDFViewer from './components/PDFViewer';
import LabelForm from './components/LabelForm';
import VerifyLabels from './components/VerifyLabels';
import './index.css';

function App() {
  const [file, setFile] = useState(null);
  const [numPages, setNumPages] = useState(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [labels, setLabels] = useState({});

  const onFileChange = (event) => {
    const selectedFile = event.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setPageNumber(1);
      setLabels({});
      setNumPages(null);
    }
  };

  const onDocumentLoadSuccess = ({ numPages }) => {
    setNumPages(numPages);
  };

  const handlePageChange = (newPage) => {
    if (newPage >= 1 && newPage <= (numPages || 1)) {
      setPageNumber(newPage);
    }
  };

  const handleSaveLabel = (data) => {
    setLabels(prev => ({
      ...prev,
      [pageNumber]: data
    }));

    // Auto-advance to next page if available
    if (pageNumber < numPages) {
      setPageNumber(prev => prev + 1);
    }
  };

  const handleSkip = () => {
    // Just advance without saving (or maybe save as skipped? Requirement says "skip a page if desired", implying no label or explicit skip)
    // I'll just advance. If they want to come back, they can.
    if (pageNumber < numPages) {
      setPageNumber(prev => prev + 1);
    }
  };

  const handleExport = async () => {
    const jsonString = JSON.stringify(labels, null, 2);
    const filename = `labels_${new Date().toISOString().slice(0, 10)}.json`;

    try {
      // Try File System Access API first (Chrome/Edge/Opera)
      if (window.showSaveFilePicker) {
        const handle = await window.showSaveFilePicker({
          suggestedName: filename,
          types: [{
            description: 'JSON File',
            accept: { 'application/json': ['.json'] },
          }],
        });
        const writable = await handle.createWritable();
        await writable.write(jsonString);
        await writable.close();
        alert('File saved successfully!');
        return;
      }
    } catch (err) {
      // Ignore if user cancelled the picker
      if (err.name === 'AbortError') return;
      console.error('File System Access API error, falling back to download:', err);
    }

    // Fallback to standard download
    const blob = new Blob([jsonString], { type: 'application/json' });
    const url = URL.createObjectURL(blob);

    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();

    // Cleanup
    setTimeout(() => {
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    }, 100);
  };

  const [activeTab, setActiveTab] = useState('label');

  // ... (keep existing handlers)

  return (
    <div className="app-container">
      <header>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <FileText size={24} color="var(--primary-color)" />
          <h1>PDF Labeler</h1>
        </div>

        <div style={{ display: 'flex', gap: '10px', marginLeft: '40px' }}>
          <button
            className={`btn ${activeTab === 'label' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setActiveTab('label')}
          >
            Label Data
          </button>
          <button
            className={`btn ${activeTab === 'verify' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setActiveTab('verify')}
          >
            Verify Labels
          </button>
        </div>

        {activeTab === 'label' && Object.keys(labels).length > 0 && (
          <button className="btn btn-primary" onClick={handleExport} style={{ marginLeft: 'auto' }}>
            <Download size={16} /> Export JSON
          </button>
        )}
      </header>

      <main className="main-content" style={{ padding: 0, overflow: 'hidden' }}>
        {activeTab === 'label' ? (
          <div style={{ display: 'flex', height: '100%', padding: '20px', gap: '20px' }}>
            <div className="pdf-section">
              {file ? (
                <PDFViewer
                  file={file}
                  pageNumber={pageNumber}
                  onDocumentLoadSuccess={onDocumentLoadSuccess}
                  onPageChange={handlePageChange}
                />
              ) : (
                <div style={{ textAlign: 'center', color: 'var(--secondary-color)', marginTop: '100px' }}>
                  <Upload size={48} style={{ marginBottom: '20px', opacity: 0.5 }} />
                  <h2>Upload a PDF to start labeling</h2>
                  <p>Select a file from the controls on the right</p>
                </div>
              )}
            </div>

            <div className="controls-section">
              <div className="file-input-wrapper">
                <label className="file-input-label">Load PDF Document</label>
                <input
                  type="file"
                  accept=".pdf"
                  onChange={onFileChange}
                  style={{ width: '100%' }}
                />
              </div>

              {file && (
                <>
                  <LabelForm
                    pageNumber={pageNumber}
                    initialData={labels[pageNumber]}
                    onSave={handleSaveLabel}
                    onSkip={handleSkip}
                  />

                  <div style={{ marginTop: 'auto' }}>
                    <div className="section-title">Current Page Data</div>
                    <div className="json-preview">
                      {labels[pageNumber] ? JSON.stringify(labels[pageNumber], null, 2) : '(No data saved for this page)'}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        ) : (
          <VerifyLabels />
        )}
      </main>
    </div>
  );
}

export default App;
