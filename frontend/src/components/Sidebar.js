// Sidebar.js
import React from 'react';

const NAV_ITEMS = [
  { id: 'dashboard', icon: '🏠', label: 'Dashboard' },
  { id: 'mental-health', icon: '🧠', label: 'Mental Health' },
  { id: 'sepsis', icon: '🩺', label: 'Sepsis Prediction' },
  { id: 'tumor', icon: '🔬', label: 'Tumor Detection' },
  { id: 'risk-score', icon: '⚡', label: 'Patient Risk Score' },
];

export default function Sidebar({ activePage, setActivePage }) {
  return (
    <aside className="sidebar">
      {NAV_ITEMS.map(item => (
        <button
          key={item.id}
          className={`nav-item ${activePage === item.id ? 'active' : ''}`}
          onClick={() => setActivePage(item.id)}
        >
          <span className="nav-icon">{item.icon}</span>
          <span className="nav-label">{item.label}</span>
        </button>
      ))}
      <style>{`
        .sidebar { width: 220px; background: white; border-right: 1px solid #e9ecef; padding: 16px 8px; display: flex; flex-direction: column; gap: 4px; min-height: calc(100vh - 60px); }
        .nav-item { display: flex; align-items: center; gap: 10px; width: 100%; padding: 10px 14px; border: none; background: none; border-radius: 8px; cursor: pointer; text-align: left; transition: all 0.15s; }
        .nav-item:hover { background: #f8f9fa; }
        .nav-item.active { background: #e8f0fe; color: #1a73e8; font-weight: 600; }
        .nav-icon { font-size: 18px; }
        .nav-label { font-size: 14px; }
      `}</style>
    </aside>
  );
}
