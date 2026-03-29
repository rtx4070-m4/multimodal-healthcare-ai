import React, { useState, useEffect } from 'react';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const StatCard = ({ title, value, subtitle, color, icon }) => (
  <div className="stat-card" style={{ borderLeft: `4px solid ${color}` }}>
    <div className="stat-icon">{icon}</div>
    <div className="stat-content">
      <h3>{title}</h3>
      <div className="stat-value" style={{ color }}>{value}</div>
      <p className="stat-subtitle">{subtitle}</p>
    </div>
  </div>
);

const RiskBadge = ({ level }) => {
  const colors = { low: '#28a745', medium: '#ffc107', high: '#fd7e14', critical: '#dc3545' };
  return (
    <span className="risk-badge" style={{ backgroundColor: colors[level] || '#6c757d' }}>
      {level?.toUpperCase()}
    </span>
  );
};

export default function Dashboard() {
  const [systemStatus, setSystemStatus] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then(r => r.json())
      .then(data => { setSystemStatus(data); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  return (
    <div className="page-container">
      <div className="page-header">
        <h1>🏥 Multimodal Health AI Dashboard</h1>
        <p>Comprehensive patient risk assessment powered by AI</p>
      </div>

      {/* System Status */}
      <div className="section">
        <h2>System Status</h2>
        {loading ? (
          <div className="loading-spinner">Connecting to API...</div>
        ) : systemStatus ? (
          <div className="status-grid">
            <div className={`status-indicator ${systemStatus.status === 'healthy' ? 'healthy' : 'degraded'}`}>
              {systemStatus.status === 'healthy' ? '✅' : '⚠️'} API {systemStatus.status}
            </div>
            {Object.entries(systemStatus.models_loaded || {}).map(([model, loaded]) => (
              <div key={model} className={`status-indicator ${loaded ? 'healthy' : 'degraded'}`}>
                {loaded ? '✅' : '❌'} {model.replace('_', ' ').toUpperCase()}
              </div>
            ))}
          </div>
        ) : (
          <div className="error-message">⚠️ Cannot connect to API. Make sure the server is running.</div>
        )}
      </div>

      {/* Stats */}
      <div className="stats-grid">
        <StatCard title="Mental Health" value="3 Models" subtitle="BERT, BioBERT, RoBERTa" color="#6f42c1" icon="🧠" />
        <StatCard title="Predictive Analytics" value="4 Models" subtitle="XGBoost, LightGBM, RF, NN" color="#fd7e14" icon="📊" />
        <StatCard title="Computer Vision" value="3 Models" subtitle="ResNet50, EfficientNet, ViT" color="#20c997" icon="🔬" />
        <StatCard title="Multimodal Fusion" value="Active" subtitle="Attention-based fusion" color="#0d6efd" icon="🔗" />
      </div>

      {/* Feature Overview */}
      <div className="section">
        <h2>Module Overview</h2>
        <div className="module-grid">
          <div className="module-card">
            <div className="module-icon">🧠</div>
            <h3>NLP Mental Health Detection</h3>
            <p>Analyze patient text notes for depression, anxiety, PTSD, and suicide risk using transformer models.</p>
            <ul>
              <li>Depression Detection</li>
              <li>Suicide Risk Assessment</li>
              <li>Anxiety Classification</li>
              <li>PTSD Detection</li>
            </ul>
          </div>
          <div className="module-card">
            <div className="module-icon">🩺</div>
            <h3>Predictive Healthcare Analytics</h3>
            <p>Predict clinical outcomes from EHR data including vitals, labs, and demographics.</p>
            <ul>
              <li>Sepsis Onset Prediction</li>
              <li>Hospital Readmission</li>
              <li>Mortality Risk</li>
              <li>Disease Progression</li>
            </ul>
          </div>
          <div className="module-card">
            <div className="module-icon">🔬</div>
            <h3>Medical Image Diagnosis</h3>
            <p>Analyze MRI, CT, and X-ray images for tumor detection and lesion segmentation.</p>
            <ul>
              <li>Tumor Detection</li>
              <li>Lesion Segmentation</li>
              <li>Anomaly Detection</li>
              <li>Grad-CAM Visualization</li>
            </ul>
          </div>
          <div className="module-card">
            <div className="module-icon">⚡</div>
            <h3>Patient Risk Score</h3>
            <p>Combine all modalities via attention-based fusion for a holistic patient risk assessment.</p>
            <ul>
              <li>Multimodal Fusion</li>
              <li>SHAP Explanations</li>
              <li>Clinical Recommendations</li>
              <li>Risk Level Classification</li>
            </ul>
          </div>
        </div>
      </div>

      <style>{`
        .page-container { padding: 24px; max-width: 1200px; }
        .page-header { margin-bottom: 32px; }
        .page-header h1 { font-size: 28px; color: #1a1a2e; margin: 0 0 8px 0; }
        .page-header p { color: #666; margin: 0; }
        .section { margin-bottom: 32px; }
        .section h2 { font-size: 20px; color: #333; margin-bottom: 16px; border-bottom: 2px solid #e9ecef; padding-bottom: 8px; }
        .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 32px; }
        .stat-card { background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); display: flex; align-items: center; gap: 16px; }
        .stat-icon { font-size: 32px; }
        .stat-content h3 { margin: 0 0 4px 0; font-size: 13px; color: #666; text-transform: uppercase; }
        .stat-value { font-size: 22px; font-weight: 700; }
        .stat-subtitle { margin: 4px 0 0 0; font-size: 12px; color: #888; }
        .status-grid { display: flex; gap: 12px; flex-wrap: wrap; }
        .status-indicator { padding: 8px 16px; border-radius: 20px; font-size: 13px; font-weight: 500; }
        .status-indicator.healthy { background: #d4edda; color: #155724; }
        .status-indicator.degraded { background: #fff3cd; color: #856404; }
        .module-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; }
        .module-card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
        .module-icon { font-size: 36px; margin-bottom: 12px; }
        .module-card h3 { margin: 0 0 8px 0; color: #1a1a2e; font-size: 16px; }
        .module-card p { color: #666; font-size: 14px; margin-bottom: 12px; }
        .module-card ul { margin: 0; padding-left: 16px; color: #555; font-size: 13px; }
        .module-card ul li { margin-bottom: 4px; }
        .loading-spinner { color: #666; font-style: italic; }
        .error-message { background: #fff3cd; color: #856404; padding: 12px 16px; border-radius: 8px; }
      `}</style>
    </div>
  );
}
