// SepsisPage.js
import React, { useState } from 'react';
const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

export default function SepsisPage() {
  const [patientId, setPatientId] = useState('PT-' + Math.floor(Math.random() * 90000 + 10000));
  const [features, setFeatures] = useState({
    age: 65, heart_rate: 110, blood_pressure_sys: 90, blood_pressure_dia: 60,
    temperature: 38.9, spo2: 93, respiratory_rate: 24, wbc: 15.2,
    lactate: 2.8, creatinine: 1.8, glucose: 140, sodium: 138,
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const RISK_COLORS = { low: '#28a745', medium: '#ffc107', high: '#fd7e14', critical: '#dc3545' };

  const handleChange = (key, value) => {
    setFeatures(prev => ({ ...prev, [key]: parseFloat(value) || 0 }));
  };

  const handleSubmit = async () => {
    setLoading(true); setError(null); setResult(null);
    try {
      const res = await fetch(`${API_URL}/sepsis_prediction`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patient_id: patientId, clinical_features: features }),
      });
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      setResult(await res.json());
    } catch (err) { setError(`Prediction failed: ${err.message}`); }
    finally { setLoading(false); }
  };

  const InputField = ({ label, field, unit, min, max, step }) => (
    <div className="input-field">
      <label>{label}</label>
      <div className="input-row">
        <input type="number" value={features[field]} min={min} max={max} step={step || 1}
          onChange={e => handleChange(field, e.target.value)} className="num-input" />
        {unit && <span className="unit">{unit}</span>}
      </div>
    </div>
  );

  return (
    <div className="page-container">
      <div className="page-header">
        <h1>🩺 Sepsis Risk Prediction</h1>
        <p>Predict sepsis onset using XGBoost trained on clinical vitals and lab values</p>
      </div>
      <div className="two-col">
        <div className="card">
          <h2>Clinical Features</h2>
          <div className="form-group">
            <label>Patient ID</label>
            <input className="form-input" value={patientId} onChange={e => setPatientId(e.target.value)} />
          </div>
          <h4 style={{margin:'16px 0 10px',color:'#555'}}>Vitals</h4>
          <div className="inputs-grid">
            <InputField label="Heart Rate" field="heart_rate" unit="bpm" min={30} max={250} />
            <InputField label="BP Systolic" field="blood_pressure_sys" unit="mmHg" min={60} max={250} />
            <InputField label="BP Diastolic" field="blood_pressure_dia" unit="mmHg" min={30} max={150} />
            <InputField label="Temperature" field="temperature" unit="°C" min={34} max={42} step={0.1} />
            <InputField label="SpO2" field="spo2" unit="%" min={70} max={100} />
            <InputField label="Resp Rate" field="respiratory_rate" unit="/min" min={5} max={60} />
          </div>
          <h4 style={{margin:'16px 0 10px',color:'#555'}}>Lab Values</h4>
          <div className="inputs-grid">
            <InputField label="WBC" field="wbc" unit="×10³" min={0} max={100} step={0.1} />
            <InputField label="Lactate" field="lactate" unit="mmol/L" min={0} max={20} step={0.1} />
            <InputField label="Creatinine" field="creatinine" unit="mg/dL" min={0} max={15} step={0.1} />
            <InputField label="Glucose" field="glucose" unit="mg/dL" min={40} max={600} />
            <InputField label="Sodium" field="sodium" unit="mEq/L" min={120} max={165} />
            <InputField label="Age" field="age" unit="yrs" min={0} max={120} />
          </div>
          {error && <div className="error-box">{error}</div>}
          <button className="btn-primary" onClick={handleSubmit} disabled={loading}>
            {loading ? '⏳ Predicting...' : '🔍 Predict Sepsis Risk'}
          </button>
        </div>
        <div className="card">
          <h2>Prediction Result</h2>
          {!result ? (
            <div className="empty-results">Enter clinical data and click predict</div>
          ) : (
            <>
              <div className="result-box" style={{ borderColor: RISK_COLORS[result.risk_level], background: RISK_COLORS[result.risk_level] + '15' }}>
                <div className="result-main">
                  <span className="risk-percent" style={{ color: RISK_COLORS[result.risk_level] }}>
                    {(result.sepsis_probability * 100).toFixed(1)}%
                  </span>
                  <span className="risk-label">Sepsis Probability</span>
                </div>
                <div className="result-badges">
                  <span className="badge" style={{ background: RISK_COLORS[result.risk_level] }}>{result.risk_level?.toUpperCase()}</span>
                  {result.sepsis_predicted && <span className="badge badge-alert">SEPSIS ALERT</span>}
                </div>
              </div>
              <div className="features-section">
                <h4>Top Risk Factors (SHAP)</h4>
                {Object.entries(result.top_risk_factors || {}).map(([feat, imp]) => (
                  <div key={feat} className="feat-row">
                    <span className="feat-name">{feat.replace('_', ' ')}</span>
                    <div className="feat-bar-track">
                      <div className="feat-bar-fill" style={{ width: `${(imp / Math.max(...Object.values(result.top_risk_factors))) * 100}%` }} />
                    </div>
                    <span className="feat-val">{imp.toFixed(3)}</span>
                  </div>
                ))}
              </div>
              <div className="meta-info">
                <p><strong>Model:</strong> {result.model_version}</p>
                <p><strong>Processing:</strong> {result.processing_time_ms}ms</p>
              </div>
            </>
          )}
        </div>
      </div>
      <style>{`
        .page-container{padding:24px;max-width:1000px}.page-header{margin-bottom:24px}.page-header h1{font-size:26px;color:#1a1a2e;margin:0 0 6px}.page-header p{color:#666;margin:0}
        .two-col{display:grid;grid-template-columns:1fr 1fr;gap:24px}@media(max-width:768px){.two-col{grid-template-columns:1fr}}
        .card{background:white;border-radius:12px;padding:24px;box-shadow:0 2px 10px rgba(0,0,0,.08)}.card h2{font-size:18px;margin:0 0 20px;color:#333;border-bottom:1px solid #e9ecef;padding-bottom:12px}
        .inputs-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:8px}
        .input-field label{font-size:12px;font-weight:600;color:#555;display:block;margin-bottom:4px}
        .input-row{display:flex;align-items:center;gap:4px}.num-input{width:100%;padding:6px 8px;border:1px solid #dee2e6;border-radius:6px;font-size:13px}.unit{font-size:11px;color:#888;white-space:nowrap}
        .form-group{margin-bottom:16px}.form-group label{font-size:13px;font-weight:600;color:#555;display:block;margin-bottom:6px}.form-input{width:100%;padding:8px 12px;border:1px solid #dee2e6;border-radius:8px;font-size:14px;box-sizing:border-box}
        .btn-primary{background:#fd7e14;color:white;border:none;padding:12px 24px;border-radius:8px;font-size:15px;font-weight:600;cursor:pointer;width:100%;margin-top:16px}
        .btn-primary:hover:not(:disabled){background:#e8690a}.btn-primary:disabled{opacity:.6;cursor:not-allowed}
        .error-box{background:#f8d7da;color:#721c24;padding:12px;border-radius:8px;margin-top:12px;font-size:14px}
        .empty-results{color:#888;text-align:center;padding:40px 20px;font-style:italic}
        .result-box{border:3px solid;border-radius:12px;padding:20px;text-align:center;margin-bottom:20px}
        .result-main{display:flex;flex-direction:column;align-items:center;margin-bottom:12px}
        .risk-percent{font-size:48px;font-weight:800;line-height:1}.risk-label{font-size:14px;color:#666}
        .result-badges{display:flex;gap:8px;justify-content:center}
        .badge{padding:4px 12px;border-radius:12px;color:white;font-size:12px;font-weight:700}.badge-alert{background:#dc3545}
        .features-section h4{margin:0 0 12px;font-size:14px;color:#555}
        .feat-row{display:flex;align-items:center;gap:8px;margin-bottom:8px}.feat-name{width:100px;font-size:12px;color:#555}
        .feat-bar-track{flex:1;height:8px;background:#e9ecef;border-radius:4px;overflow:hidden}.feat-bar-fill{height:100%;background:#fd7e14;border-radius:4px}
        .feat-val{width:40px;text-align:right;font-size:12px;color:#333}
        .meta-info{margin-top:16px;padding-top:12px;border-top:1px solid #e9ecef}.meta-info p{margin:3px 0;font-size:13px;color:#666}
      `}</style>
    </div>
  );
}
