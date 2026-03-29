// Header.js
import React from 'react';

export default function Header() {
  return (
    <header className="header">
      <div className="header-logo">
        <span className="logo-icon">🏥</span>
        <span className="logo-text">Multimodal Health AI</span>
        <span className="logo-version">v1.0</span>
      </div>
      <div className="header-right">
        <span className="header-badge">Research Grade</span>
        <span className="header-badge ml-badge">PyTorch · FastAPI · React</span>
      </div>
      <style>{`
        .header { height: 60px; background: #1a1a2e; color: white; display: flex; align-items: center; justify-content: space-between; padding: 0 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.2); }
        .header-logo { display: flex; align-items: center; gap: 10px; }
        .logo-icon { font-size: 24px; }
        .logo-text { font-size: 18px; font-weight: 700; }
        .logo-version { font-size: 12px; background: rgba(255,255,255,0.15); padding: 2px 8px; border-radius: 10px; }
        .header-right { display: flex; gap: 8px; }
        .header-badge { font-size: 12px; background: rgba(255,255,255,0.1); padding: 4px 10px; border-radius: 12px; }
        .ml-badge { background: rgba(13,110,253,0.4); }
        .app-body { display: flex; min-height: calc(100vh - 60px); }
        .main-content { flex: 1; background: #f8f9fa; overflow-y: auto; }
      `}</style>
    </header>
  );
}
