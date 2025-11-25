import React, { useState, useEffect } from 'react';
import { FileText, Check, Save } from 'lucide-react';
import PDFViewer from './PDFViewer';

const VerifyLabels = () => {
    const [files, setFiles] = useState([]);
    const [selectedFile, setSelectedFile] = useState(null);
    const [pdfUrl, setPdfUrl] = useState(null);
    const [labels, setLabels] = useState({});
    const [pageNumber, setPageNumber] = useState(1);
    const [numPages, setNumPages] = useState(null);
    const [loading, setLoading] = useState(false);

    useEffect(() => {
        fetchFiles();
    }, []);

    const fetchFiles = async () => {
        try {
            const response = await fetch('/api/files');
            const data = await response.json();
            setFiles(data);
        } catch (error) {
            console.error('Error fetching files:', error);
        }
    };

    const loadFile = async (filename) => {
        setLoading(true);
        setSelectedFile(filename);
        setPageNumber(1);
        setNumPages(null);

        // Load PDF URL
        setPdfUrl(`/api/pdfs/${filename}`);

        // Load Labels
        try {
            const response = await fetch(`/api/labels/${filename}`);
            if (response.ok) {
                const data = await response.json();
                setLabels(data);
            } else {
                setLabels({});
            }
        } catch (error) {
            console.error('Error fetching labels:', error);
            setLabels({});
        }
        setLoading(false);
    };

    const onDocumentLoadSuccess = ({ numPages }) => {
        setNumPages(numPages);
    };

    const handlePageChange = (newPage) => {
        if (newPage >= 1 && newPage <= (numPages || 1)) {
            setPageNumber(newPage);
        }
    };

    const handleLabelChange = async (colIndex, value) => {
        // Current page labels
        // Note: labels keys are strings "1", "2", etc.
        // The inference script uses 1-based indexing for keys.
        // However, the inference script output format is: "2": [0, 0, 0]
        // So we need to be careful with keys.

        // Let's ensure we have an array for the current page
        const currentLabels = labels[pageNumber] || [0, 0, 0];
        const newLabels = [...currentLabels];
        newLabels[colIndex] = value;

        const updatedLabels = {
            ...labels,
            [pageNumber]: newLabels
        };

        setLabels(updatedLabels);

        // Auto-save
        try {
            await fetch(`/api/labels/${selectedFile}`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(updatedLabels),
            });
        } catch (error) {
            console.error('Error saving labels:', error);
        }
    };

    // Helper to get radio checked state
    const isChecked = (colIndex, value) => {
        const currentLabels = labels[pageNumber];
        if (!currentLabels) return value === 0; // Default to text if no label? Or maybe nothing.
        // Inference script: 1 = Ad, 0 = Text
        return currentLabels[colIndex] === value;
    };

    return (
        <div style={{ display: 'flex', height: 'calc(100vh - 60px)' }}>
            {/* Sidebar */}
            <div style={{
                width: '250px',
                borderRight: '1px solid #eee',
                overflowY: 'auto',
                padding: '10px'
            }}>
                <h3>Files</h3>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '5px' }}>
                    {files.map(file => (
                        <button
                            key={file.filename}
                            onClick={() => loadFile(file.filename)}
                            style={{
                                padding: '8px',
                                textAlign: 'left',
                                backgroundColor: selectedFile === file.filename ? '#e6f7ff' : 'transparent',
                                border: 'none',
                                borderRadius: '4px',
                                cursor: 'pointer',
                                display: 'flex',
                                alignItems: 'center',
                                justifyContent: 'space-between',
                                fontSize: '12px'
                            }}
                        >
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                {file.filename}
                            </span>
                            {file.hasLabels && <Check size={12} color="green" />}
                        </button>
                    ))}
                </div>
            </div>

            {/* Main Content */}
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
                {selectedFile ? (
                    <>
                        {/* Top Bar: Verification Controls */}
                        <div style={{
                            padding: '15px',
                            borderBottom: '1px solid #eee',
                            backgroundColor: '#f9f9f9',
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center'
                        }}>
                            <div>
                                <strong>Page {pageNumber}</strong>
                                <span style={{ marginLeft: '20px', color: '#666' }}>
                                    Verify Columns (Text vs Ad)
                                </span>
                            </div>

                            <div style={{ display: 'flex', gap: '20px' }}>
                                {[0, 1, 2].map(col => (
                                    <div key={col} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                                        <span style={{ fontSize: '12px', marginBottom: '5px' }}>Column {col + 1}</span>
                                        <div style={{ display: 'flex', gap: '10px' }}>
                                            <label style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '4px' }}>
                                                <input
                                                    type="radio"
                                                    name={`col-${col}`}
                                                    checked={isChecked(col, 0)}
                                                    onChange={() => handleLabelChange(col, 0)}
                                                /> Text
                                            </label>
                                            <label style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '4px' }}>
                                                <input
                                                    type="radio"
                                                    name={`col-${col}`}
                                                    checked={isChecked(col, 1)}
                                                    onChange={() => handleLabelChange(col, 1)}
                                                /> Ad
                                            </label>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        </div>

                        {/* PDF Viewer */}
                        <div style={{ flex: 1, overflow: 'hidden', padding: '20px', backgroundColor: '#f0f0f0' }}>
                            <PDFViewer
                                file={pdfUrl}
                                pageNumber={pageNumber}
                                onDocumentLoadSuccess={onDocumentLoadSuccess}
                                onPageChange={handlePageChange}
                            />
                        </div>
                    </>
                ) : (
                    <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#999' }}>
                        Select a file to verify
                    </div>
                )}
            </div>
        </div>
    );
};

export default VerifyLabels;
