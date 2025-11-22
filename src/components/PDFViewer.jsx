import React, { useState } from 'react';
import { Document, Page, pdfjs } from 'react-pdf';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import 'react-pdf/dist/Page/AnnotationLayer.css';
import 'react-pdf/dist/Page/TextLayer.css';

// Set up the worker
pdfjs.GlobalWorkerOptions.workerSrc = new URL(
    'pdfjs-dist/build/pdf.worker.min.mjs',
    import.meta.url,
).toString();

const PDFViewer = ({ file, pageNumber, onDocumentLoadSuccess, onPageChange }) => {
    const [numPages, setNumPages] = useState(null);

    const handleLoadSuccess = ({ numPages }) => {
        setNumPages(numPages);
        onDocumentLoadSuccess({ numPages });
    };

    return (
        <div className="pdf-viewer-container">
            <div className="pdf-controls">
                <span className="page-info">
                    Page {pageNumber} of {numPages || '--'}
                </span>
                <div style={{ display: 'flex', gap: '10px' }}>
                    <button
                        className="btn btn-outline"
                        disabled={pageNumber <= 1}
                        onClick={() => onPageChange(pageNumber - 1)}
                    >
                        <ChevronLeft size={16} /> Previous
                    </button>
                    <button
                        className="btn btn-outline"
                        disabled={pageNumber >= numPages}
                        onClick={() => onPageChange(pageNumber + 1)}
                    >
                        Next <ChevronRight size={16} />
                    </button>
                </div>
            </div>

            <div className="document-wrapper">
                <Document
                    file={file}
                    onLoadSuccess={handleLoadSuccess}
                    loading={<div className="loading">Loading PDF...</div>}
                    error={<div className="error">Failed to load PDF file.</div>}
                >
                    <Page
                        pageNumber={pageNumber}
                        renderTextLayer={false}
                        renderAnnotationLayer={false}
                        width={600}
                    />
                </Document>
            </div>
        </div>
    );
};

export default PDFViewer;
