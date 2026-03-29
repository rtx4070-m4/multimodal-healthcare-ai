import React, { useState, useRef } from 'react';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

export default function TumorPage() {
  const [patientId, setPatientId] = useState('PT-' + Math.floor(Math.random() * 90000 + 10000));
  const [imageType, setImageType] = useState('xray');
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const fileRef = useRef(null);

  const handleFileChange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    setFile(f);
    setResult(null);
    const reader = new FileReader();
    reader.onload = (ev) => setPreview(ev.target.result);
    reader.readAsDataURL(f);
  };

  const handleSubmit = async () => {
    if (!file) { setError('Please select a medical image.'); return; }
    setLoading(true); setError(null); setResult(null);

    const formData = new FormData();
    formData.append('patient_id', patientId);
    formData.append('image_type', imageType);
    formData.append('file', file);

    try {
      const res = await fetch(`${API_URL}/tumor_detection`, { method: 'POST', body: formData });
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      setResult(await res.json());
    } catch (err) {
      setError(`Detection failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const tumorColors = { no_tumor: '#28a745', benign: '#ffc107', malignant: '#dc3545' };

  return (
    <div className="page-container">
      <div className="page-header">
        <h1>🔬 Tumor Detection</h1>
        <p>Analyze medical images (MRI, CT, X-ray) using ResNet50, EfficientNet, and Vision Transformer</p>
      </div>

      <div className="two-col">
        {/* Input */}
        <div className="card">
          <h2>Upload Medical Image</h2>
          <div className="form-row">
            <div className="form-group">
              <label>Patient ID</label>
              <input className="form-input" value={patientId} onChange={e => setPatientId(e.target.value)} />
            </div>
            <div className="form-group">
              <label>Image Type</label>
              <select className="form-select" value={imageType} onChange={e => setImageType(e.target.value)}>
                <option value="xray">X-Ray</option>
                <option value="mri">MRI</option>
                <option value="ct">CT Scan</option>
              </select>
            </div>
          </div>

          <div
            className="dropzone"
            onClick={() => fileRef.current.click()}
            onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) { setFile(f); const r = new FileReader(); r.onload = ev => setPreview(ev.target.result); r.readAsDataURL(f); }}}
          >
            {preview ? (
              <img src={preview} alt="Preview" className="preview-img" />
            ) : (
              <div className="dropzone-placeholder">
                <span className="dropzone-icon">🖼️</span>
                <p>Click or drag & drop to upload</p>
                <p className="dropzone-hint">JPEG, PNG supported</p>
              </div>
            )}
          </div>
          <input ref={fileRef} type="file" accept="image/*" onChange={handleFileChange} style={{ display: 'none' }} />
          {file && <p className="file-info">📎 {file.name} ({(file.size / 1024).toFixed(1)} KB)</p>}

          {error && <div className="error-box">{error}</div>}
          <button className="btn-primary" onClick={handleSubmit} disabled={loading || !file}>
            {loading ? '⏳ Analyzing...' : '🔍 Detect Tumor'}
          </button>
        </div>

        {/* Results */}
        <div className="card">
          <h2>Detection Results</h2>
          {!result ? (
            <div className="empty-results">Upload and analyze an image to see results</div>
          ) : (
            <>
              <div className="detection-result" style={{ borderColor: tumorColors[result.tumor_class] || '#dee2e6' }}>
                <div className="detection-icon">
                  {result.tumor_detected ? '🔴' : '🟢'}
                </div>
                <div>
                  <h3 style={{ color: tumorColors[result.tumor_class] }}>
                    {result.tumor_class?.replace('_', ' ').toUpperCase()}
                  </h3>
                  <p>Confidence: <strong>{(result.confidence * 100).toFixed(1)}%</strong></p>
                  <p>Tumor Detected: <strong>{result.tumor_detected ? 'YES' : 'NO'}</strong></p>
                </div>
              </div>

              <div className="class-probs">
                <h4>Class Probabilities</h4>
                {Object.entries(result.class_probabilities || {}).map(([cls, prob]) => (
                  <div key={cls} className="prob-row">
                    <span className="prob-label">{cls.replace('_', ' ')}</span>
                    <div className="prob-track">
                      <div
                        className="prob-fill"
                        style={{ width: `${prob * 100}%`, backgroundColor: tumorColors[cls] || '#0d6efd' }}
                      />
                    </div>
                    <span className="prob-val">{(prob * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>

              <div className="meta-info">
                <p><strong>Model:</strong> {result.model_version}</p>
                <p><strong>Image Type:</strong> {result.image_type}</p>
                <p><strong>Processing:</strong> {result.processing_time_ms}ms</p>
                {result.gradcam_available && <p>🔥 <strong>Grad-CAM heatmap available</strong></p>}
              </div>
            </>
          )}
        </div>
      </div>

      <style>{`
        .page-container { padding: 24px; max-width: 1000px; }
        .page-header { margin-bottom: 24px; }
        .page-header h1 { font-size: 26px; color: #1a1a2e; margin: 0 0 6px; }
        .page-header p { color: #666; margin: 0; }
        .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
        @media(max-width: 768px) { .two-col { grid-template-columns: 1fr; } }
        .card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
        .card h2 { font-size: 18px; margin: 0 0 20px; color: #333; border-bottom: 1px solid #e9ecef; padding-bottom: 12px; }
        .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 16px; }
        .form-group { display: flex; flex-direction: column; gap: 6px; }
        .form-group label { font-size: 13px; font-weight: 600; color: #555; }
        .form-input, .form-select { padding: 8px 12px; border: 1px solid #dee2e6; border-radius: 8px; font-size: 14px; }
        .dropzone { border: 2px dashed #dee2e6; border-radius: 10px; padding: 20px; text-align: center; cursor: pointer; min-height: 200px; display: flex; align-items: center; justify-content: center; margin-bottom: 12px; transition: border-color 0.2s; }
        .dropzone:hover { border-color: #0d6efd; }
        .preview-img { max-width: 100%; max-height: 200px; border-radius: 8px; object-fit: contain; }
        .dropzone-icon { font-size: 40px; }
        .dropzone-placeholder p { margin: 8px 0 0; color: #666; }
        .dropzone-hint { font-size: 12px; color: #999; }
        .file-info { font-size: 13px; color: #555; margin-bottom: 12px; }
        .btn-primary { background: #20c997; color: white; border: none; padding: 12px 24px; border-radius: 8px; font-size: 15px; font-weight: 600; cursor: pointer; width: 100%; }
        .btn-primary:hover:not(:disabled) { background: #1ba87e; }
        .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
        .error-box { background: #f8d7da; color: #721c24; padding: 12px; border-radius: 8px; margin-bottom: 12px; font-size: 14px; }
        .empty-results { color: #888; text-align: center; padding: 40px 20px; font-style: italic; }
        .detection-result { border: 3px solid; border-radius: 12px; padding: 20px; display: flex; align-items: center; gap: 16px; margin-bottom: 20px; }
        .detection-icon { font-size: 48px; }
        .detection-result h3 { margin: 0 0 6px; font-size: 20px; font-weight: 700; }
        .detection-result p { margin: 3px 0; font-size: 14px; color: #555; }
        .class-probs h4 { margin: 0 0 12px; font-size: 14px; color: #555; }
        .prob-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
        .prob-label { width: 90px; font-size: 13px; color: #555; text-transform: capitalize; }
        .prob-track { flex: 1; height: 10px; background: #e9ecef; border-radius: 5px; overflow: hidden; }
        .prob-fill { height: 100%; border-radius: 5px; transition: width 0.5s ease; }
        .prob-val { width: 45px; text-align: right; font-size: 13px; font-weight: 600; color: #333; }
        .meta-info { margin-top: 20px; padding-top: 16px; border-top: 1px solid #e9ecef; }
        .meta-info p { margin: 4px 0; font-size: 13px; color: #666; }
      `}</style>
    </div>
  );
}
