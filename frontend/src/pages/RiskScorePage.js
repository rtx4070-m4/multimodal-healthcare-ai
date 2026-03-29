import React, { useState } from 'react';
const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const RISK_COLORS = { low: '#28a745', medium: '#ffc107', high: '#fd7e14', critical: '#dc3545' };

export default function RiskScorePage() {
  const [patientId, setPatientId] = useState('PT-' + Math.floor(Math.random() * 90000 + 10000));
  const [textNotes, setTextNotes] = useState('');
  const [clinicalData, setClinicalData] = useState('{"age":65,"heart_rate":100,"temperature":38.5,"wbc":14,"lactate":2.2,"spo2":94}');
  const [imageFile, setImageFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async () => {
    const hasAny = textNotes.trim() || clinicalData.trim() || imageFile;
    if (!hasAny) { setError('Please provide at least one input (text, clinical data, or image).'); return; }

    setLoading(true); setError(null); setResult(null);
    const formData = new FormData();
    formData.append('patient_id', patientId);
    if (textNotes.trim()) formData.append('text_notes', textNotes);
    if (clinicalData.trim()) formData.append('clinical_data', clinicalData);
    if (imageFile) formData.append('image', imageFile);

    try {
      const res = await fetch(`${API_URL}/patient_risk_score`, { method: 'POST', body: formData });
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      setResult(await res.json());
    } catch (err) { setError(`Risk scoring failed: ${err.message}`); }
    finally { setLoading(false); }
  };

  const GaugeChart = ({ score }) => {
    const pct = Math.round(score * 100);
    const angle = -135 + (score * 270);
    const color = score < 0.25 ? '#28a745' : score < 0.5 ? '#ffc107' : score < 0.75 ? '#fd7e14' : '#dc3545';
    return (
      <div className="gauge">
        <svg viewBox="0 0 200 130" width="200" height="130">
          <path d="M 20 110 A 80 80 0 1 1 180 110" fill="none" stroke="#e9ecef" strokeWidth="20" strokeLinecap="round" />
          <path d="M 20 110 A 80 80 0 1 1 180 110" fill="none" stroke={color} strokeWidth="20" strokeLinecap="round"
            strokeDasharray={`${score * 251} 251`} />
          <text x="100" y="100" textAnchor="middle" fill={color} fontSize="32" fontWeight="800">{pct}%</text>
          <text x="100" y="120" textAnchor="middle" fill="#888" fontSize="12">Patient Risk</text>
        </svg>
      </div>
    );
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <h1>⚡ Multimodal Patient Risk Score</h1>
        <p>Combine NLP, Computer Vision, and Clinical Analytics for comprehensive patient assessment</p>
      </div>
      <div className="form-card">
        <h2>Patient Data Input</h2>
        <div className="form-group">
          <label>Patient ID</label>
          <input className="form-input" value={patientId} onChange={e => setPatientId(e.target.value)} />
        </div>
        <div className="inputs-trio">
          <div className="form-group">
            <label>📝 Clinical Notes (Optional)</label>
            <textarea className="form-textarea" rows={4} value={textNotes} onChange={e => setTextNotes(e.target.value)}
              placeholder="Patient's clinical notes or self-reported text..." />
          </div>
          <div className="form-group">
            <label>🔢 Clinical Data JSON (Optional)</label>
            <textarea className="form-textarea mono" rows={4} value={clinicalData} onChange={e => setClinicalData(e.target.value)}
              placeholder='{"age": 65, "heart_rate": 100, ...}' />
          </div>
          <div className="form-group">
            <label>🖼️ Medical Image (Optional)</label>
            <div className="file-drop" onClick={() => document.getElementById('imgUpload').click()}>
              {imageFile ? `✅ ${imageFile.name}` : 'Click to upload image'}
            </div>
            <input id="imgUpload" type="file" accept="image/*" style={{ display: 'none' }}
              onChange={e => setImageFile(e.target.files[0])} />
          </div>
        </div>
        {error && <div className="error-box">{error}</div>}
        <button className="btn-primary" onClick={handleSubmit} disabled={loading}>
          {loading ? '⏳ Computing Risk Score...' : '🚀 Compute Patient Risk Score'}
        </button>
      </div>

      {result && (
        <div className="results-section">
          <div className="result-top">
            <div className="gauge-card">
              <GaugeChart score={result.patient_risk_score || 0} />
              <div className="risk-level-display" style={{ color: RISK_COLORS[result.risk_level] }}>
                {result.risk_level?.toUpperCase()} RISK
              </div>
            </div>
            <div className="meta-card">
              <h3>Risk Classification</h3>
              {Object.entries(result.risk_class_probabilities || {}).map(([cls, prob]) => (
                <div key={cls} className="cls-row">
                  <span className="cls-name">{cls}</span>
                  <div className="cls-track">
                    <div className="cls-fill" style={{ width: `${prob * 100}%`, backgroundColor: RISK_COLORS[cls] || '#0d6efd' }} />
                  </div>
                  <span className="cls-pct">{(prob * 100).toFixed(1)}%</span>
                </div>
              ))}
              <div className="modalities-used">
                <strong>Modalities used:</strong> {result.modalities_used?.join(', ') || 'none'}
              </div>
            </div>
          </div>

          {result.recommendations?.length > 0 && (
            <div className="recs-card">
              <h3>🏥 Clinical Recommendations</h3>
              {result.recommendations.map((rec, i) => (
                <div key={i} className={`rec-item ${rec.includes('URGENT') ? 'urgent' : rec.includes('HIGH') ? 'high' : 'normal'}`}>
                  {rec}
                </div>
              ))}
            </div>
          )}

          <div className="processing-info">
            <span>Model: {result.model_version}</span>
            <span>Processing: {result.processing_time_ms}ms</span>
            <span>Patient: {result.patient_id}</span>
          </div>
        </div>
      )}

      <style>{`
        .page-container{padding:24px;max-width:1000px}.page-header{margin-bottom:24px}.page-header h1{font-size:26px;color:#1a1a2e;margin:0 0 6px}.page-header p{color:#666;margin:0}
        .form-card,.result-top,.recs-card{background:white;border-radius:12px;padding:24px;box-shadow:0 2px 10px rgba(0,0,0,.08);margin-bottom:20px}
        .form-card h2{font-size:18px;margin:0 0 20px;color:#333;border-bottom:1px solid #e9ecef;padding-bottom:12px}
        .form-group{display:flex;flex-direction:column;gap:6px;margin-bottom:16px}.form-group label{font-size:13px;font-weight:600;color:#555}
        .form-input{padding:8px 12px;border:1px solid #dee2e6;border-radius:8px;font-size:14px}.form-textarea{padding:10px;border:1px solid #dee2e6;border-radius:8px;font-size:14px;font-family:inherit;resize:vertical}.form-textarea.mono{font-family:monospace;font-size:12px}
        .inputs-trio{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}@media(max-width:768px){.inputs-trio{grid-template-columns:1fr}}
        .file-drop{border:2px dashed #dee2e6;border-radius:8px;padding:32px 16px;text-align:center;cursor:pointer;color:#888;font-size:14px;transition:border-color .2s}.file-drop:hover{border-color:#0d6efd}
        .btn-primary{background:#0d6efd;color:white;border:none;padding:13px;border-radius:8px;font-size:15px;font-weight:600;cursor:pointer;width:100%}.btn-primary:hover:not(:disabled){background:#0b5ed7}.btn-primary:disabled{opacity:.6;cursor:not-allowed}
        .error-box{background:#f8d7da;color:#721c24;padding:12px;border-radius:8px;margin-bottom:12px}
        .results-section{animation:fadeIn .4s ease}@keyframes fadeIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
        .result-top{display:flex;gap:24px;align-items:flex-start}@media(max-width:600px){.result-top{flex-direction:column}}
        .gauge-card{display:flex;flex-direction:column;align-items:center;min-width:200px}
        .gauge{display:flex;justify-content:center}.risk-level-display{font-size:18px;font-weight:800;margin-top:8px}
        .meta-card{flex:1}.meta-card h3{margin:0 0 14px;font-size:16px;color:#333}
        .cls-row{display:flex;align-items:center;gap:10px;margin-bottom:10px}.cls-name{width:70px;font-size:13px;color:#555;text-transform:capitalize}
        .cls-track{flex:1;height:10px;background:#e9ecef;border-radius:5px;overflow:hidden}.cls-fill{height:100%;border-radius:5px;transition:width .5s ease}
        .cls-pct{width:42px;text-align:right;font-size:13px;font-weight:600}
        .modalities-used{margin-top:16px;font-size:13px;color:#666;padding-top:12px;border-top:1px solid #e9ecef}
        .recs-card h3{margin:0 0 14px;font-size:16px;color:#333}
        .rec-item{padding:10px 14px;border-radius:8px;margin-bottom:8px;font-size:14px;font-weight:500}
        .rec-item.urgent{background:#f8d7da;color:#721c24;border-left:4px solid #dc3545}
        .rec-item.high{background:#fff3cd;color:#856404;border-left:4px solid #ffc107}
        .rec-item.normal{background:#d4edda;color:#155724;border-left:4px solid #28a745}
        .processing-info{display:flex;gap:20px;font-size:12px;color:#888;padding:8px 0}
      `}</style>
    </div>
  );
}
