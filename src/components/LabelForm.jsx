import React, { useEffect, useState } from 'react';
import { Save, SkipForward } from 'lucide-react';

const LabelForm = ({ pageNumber, initialData, onSave, onSkip }) => {
    const [formData, setFormData] = useState({
        isFullPageAd: false,
        isFullPageText: false,
        col1Ad: false,
        col2Ad: false,
        col3Ad: false,
        col1Text: false,
        col2Text: false,
        col3Text: false,
    });

    useEffect(() => {
        if (initialData) {
            setFormData(initialData);
        } else {
            // Reset form for new page if no data exists
            setFormData({
                isFullPageAd: false,
                isFullPageText: false,
                col1Ad: false,
                col2Ad: false,
                col3Ad: false,
                col1Text: false,
                col2Text: false,
                col3Text: false,
            });
        }
    }, [pageNumber, initialData]);

    const handleChange = (e) => {
        const { name, checked } = e.target;
        setFormData(prev => ({
            ...prev,
            [name]: checked
        }));
    };

    const handleSubmit = (e) => {
        e.preventDefault();
        onSave(formData);
    };

    return (
        <form onSubmit={handleSubmit}>
            <div className="section-title">Page Classification</div>

            <div className="form-group">
                <div className="checkbox-group">
                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="isFullPageAd"
                            checked={formData.isFullPageAd}
                            onChange={handleChange}
                        />
                        Full Page Advertisement
                    </label>



                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="isFullPageText"
                            checked={formData.isFullPageText}
                            onChange={handleChange}
                        />
                        Full Page Article Text
                    </label>
                </div>
            </div>

            <div className="section-title">Column Analysis</div>

            <div className="form-group">
                <div style={{ fontWeight: 500, marginBottom: '8px' }}>Advertisement in:</div>
                <div className="checkbox-group">
                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="col1Ad"
                            checked={formData.col1Ad}
                            onChange={handleChange}
                        />
                        Column 1
                    </label>
                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="col2Ad"
                            checked={formData.col2Ad}
                            onChange={handleChange}
                        />
                        Column 2
                    </label>
                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="col3Ad"
                            checked={formData.col3Ad}
                            onChange={handleChange}
                        />
                        Column 3
                    </label>
                </div>
            </div>

            <div className="form-group">
                <div style={{ fontWeight: 500, marginBottom: '8px' }}>Article Text in:</div>
                <div className="checkbox-group">
                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="col1Text"
                            checked={formData.col1Text}
                            onChange={handleChange}
                        />
                        Column 1
                    </label>
                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="col2Text"
                            checked={formData.col2Text}
                            onChange={handleChange}
                        />
                        Column 2
                    </label>
                    <label className="checkbox-label">
                        <input
                            type="checkbox"
                            name="col3Text"
                            checked={formData.col3Text}
                            onChange={handleChange}
                        />
                        Column 3
                    </label>
                </div>
            </div>

            <div style={{ display: 'flex', gap: '10px', marginTop: '20px' }}>
                <button type="submit" className="btn btn-primary" style={{ flex: 1 }}>
                    <Save size={16} /> Save & Next
                </button>
                <button type="button" onClick={onSkip} className="btn btn-secondary">
                    <SkipForward size={16} /> Skip
                </button>
            </div>
        </form>
    );
};

export default LabelForm;
