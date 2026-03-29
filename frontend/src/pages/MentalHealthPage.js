import React, { useState } from 'react';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const RISK_COLORS = { low: '#28a745', medium: '#ffc107', high: '#fd7e14', critical: '#dc3545' };

export default function MentalHealthPage() {
  const [text, setText] = useState('');
  const [patientId, setPatientId] = useState('PT-' + Math.floor(Math.random() * 90000 + 10000));
  const [tasks, setTasks] = useState(['depression', 'anxiety']);
  const [model, setModel] = useState('bert');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const AVAILABLE_TASKS = ['depression', 'suicide_risk', 'anxiety', 'ptsd'];

  const toggleTask = (task) => {
    setTasks(prev => prev.includes(task) ? prev.filter(t => t !== task) : [...prev, task]);
  };

  const handleSubmit = async () => {
    if (!text.trim() || text.length < 10) {
      setError('Please enter at least 10 characters of patient text.');
      return;
    }
    if (tasks.length === 0) {
      setError('Please select at least one task.');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/mental_health_predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patient_id: patientId, text, tasks, model }),
      });

      if (!response.ok) throw new Error(`API error: ${response.status}`);
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(`Prediction failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const ProbabilityBar = ({ label, value, color }) => (
    <div className="prob-bar-container">
      <div className="prob-bar-label">
        <span>{label}</span>
        <span>{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="prob-bar-track">
        <div className="prob-bar-fill" style={{ width: `${value * 100}%`, backgroundColor: color }} />
      </div>
    </div>
  );

  return (
    <div className="page-container">
      <div className="page-header">
        <h1>🧠 Mental Health Detection</h1>
        <p>Analyze patient text using BERT, BioBERT, and RoBERTa transformer models</p>
      </div>

      {/* Input Form */}
      <div className="card">
        <h2>Patient Input</h2>
        <div className="form-row">
          <div className="form-group">
            <label>Patient ID</label>
            <input className="form-input" value={patientId} onChange={e => setPatientId(e.target.value)} />
          </div>
          <div className="form-group">
            <label>Model</label>
            <select className="form-select" value={model} onChange={e => setModel(e.target.value)}>
              <option value="bert">BERT</option>
              <option value="biobert">BioBERT</option>
              <option value="roberta">RoBERTa</option>
            </select>
          </div>
        </div>

        <div className="form-group">
          <label>Tasks to Analyze</label>
          <div className="task-chips">
            {AVAILABLE_TASKS.map(task => (
              <button
                key={task}
                className={`task-chip ${tasks.includes(task) ? 'active' : ''}`}
                onClick={() => toggleTask(task)}
              >
                {task.replace('_', ' ')}
              </button>
            ))}
          </div>
        </div>

        <div className="form-group">
          <label>Patient Text / Clinical Notes</label>
          <textarea
            className="form-textarea"
            rows={6}
            value={text}
            onChange={e => setText(e.target.value)}
            placeholder="Enter patient's clinical notes, self-reported text, or any relevant narrative... (minimum 10 characters)"
          />
          <span className="char-count">{text.length} characters</span>
        </div>

        {error && <div className="error-box">{error}</div>}

        <button className="btn-primary" onClick={handleSubmit} disabled={loading}>
          {loading ? '⏳ Analyzing...' : '🔍 Analyze Mental Health Risk'}
        </button>
      </div>

      {/* Results */}
      {result && (
        <div className="card results-card">
          <h2>Analysis Results</h2>
          <div className="result-header">
            <div className="overall-risk">
              <span className="risk-label">Overall Risk Score</span>
              <div className="risk-score-circle" style={{ borderColor: RISK_COLORS[result.risk_level] }}>
                <span className="risk-score-value">{(result.overall_risk_score * 100).toFixed(0)}</span>
                <span className="risk-score-unit">%</span>
              </div>
              <span className="risk-level-badge" style={{ backgroundColor: RISK_COLORS[result.risk_level] }}>
                {result.risk_level?.toUpperCase()} RISK
              </span>
            </div>
            <div className="result-meta">
              <p><strong>Patient ID:</strong> {result.patient_id}</p>
              <p><strong>Model:</strong> {result.model_version}</p>
              <p><strong>Processing:</strong> {result.processing_time_ms}ms</p>
            </div>
          </div>

          {/* Task-specific results */}
          <div className="task-results">
            {Object.entries(result.task_predictions || {}).map(([task, pred]) => (
              <div key={task} className="task-result-card">
                <h3>{task.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}</h3>
                <div className="prediction-label">
                  Predicted: <strong>{pred.predicted_label}</strong>
                  <span className="confidence"> ({(pred.confidence * 100).toFixed(1)}% confidence)</span>
                </div>
                {pred.probabilities && (
                  <div className="probabilities">
                    {Object.entries(pred.probabilities).map(([label, prob]) => (
                      <ProbabilityBar
                        key={label}
                        label={label}
                        value={prob}
                        color={prob === Math.max(...Object.values(pred.probabilities)) ? '#6f42c1' : '#dee2e6'}
                      />
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      <style>{`
        .page-container { padding: 24px; max-width: 900px; }
        .page-header { margin-bottom: 24px; }
        .page-header h1 { font-size: 26px; color: #1a1a2e; margin: 0 0 6px; }
        .page-header p { color: #666; margin: 0; }
        .card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 24px; }
        .card h2 { font-size: 18px; margin: 0 0 20px; color: #333; border-bottom: 1px solid #e9ecef; padding-bottom: 12px; }
        .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
        .form-group { display: flex; flex-direction: column; gap: 6px; margin-bottom: 16px; }
        .form-group label { font-size: 13px; font-weight: 600; color: #555; }
        .form-input, .form-select { padding: 8px 12px; border: 1px solid #dee2e6; border-radius: 8px; font-size: 14px; }
        .form-textarea { padding: 12px; border: 1px solid #dee2e6; border-radius: 8px; font-size: 14px; resize: vertical; font-family: inherit; }
        .char-count { font-size: 12px; color: #888; text-align: right; }
        .task-chips { display: flex; gap: 8px; flex-wrap: wrap; }
        .task-chip { padding: 6px 14px; border-radius: 20px; border: 2px solid #dee2e6; background: white; cursor: pointer; font-size: 13px; transition: all 0.2s; }
        .task-chip.active { background: #6f42c1; border-color: #6f42c1; color: white; }
        .btn-primary { background: #6f42c1; color: white; border: none; padding: 12px 24px; border-radius: 8px; font-size: 15px; font-weight: 600; cursor: pointer; width: 100%; transition: background 0.2s; }
        .btn-primary:hover:not(:disabled) { background: #5a32a3; }
        .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
        .error-box { background: #f8d7da; color: #721c24; padding: 12px; border-radius: 8px; margin-bottom: 16px; font-size: 14px; }
        .result-header { display: flex; gap: 32px; align-items: flex-start; margin-bottom: 24px; }
        .overall-risk { display: flex; flex-direction: column; align-items: center; gap: 8px; }
        .risk-label { font-size: 12px; color: #666; text-transform: uppercase; font-weight: 600; }
        .risk-score-circle { width: 90px; height: 90px; border-radius: 50%; border: 4px solid; display: flex; align-items: center; justify-content: center; flex-direction: column; }
        .risk-score-value { font-size: 28px; font-weight: 700; line-height: 1; }
        .risk-score-unit { font-size: 14px; color: #888; }
        .risk-level-badge { color: white; padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 700; }
        .result-meta p { margin: 4px 0; font-size: 14px; color: #555; }
        .task-results { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; }
        .task-result-card { background: #f8f9fa; border-radius: 10px; padding: 16px; }
        .task-result-card h3 { margin: 0 0 10px; font-size: 15px; color: #333; }
        .prediction-label { font-size: 14px; color: #555; margin-bottom: 12px; }
        .confidence { color: #888; font-size: 12px; }
        .prob-bar-container { margin-bottom: 8px; }
        .prob-bar-label { display: flex; justify-content: space-between; font-size: 12px; color: #666; margin-bottom: 3px; }
        .prob-bar-track { height: 8px; background: #e9ecef; border-radius: 4px; overflow: hidden; }
        .prob-bar-fill { height: 100%; border-radius: 4px; transition: width 0.3s; }
      `}</style>
    </div>
  );
}
