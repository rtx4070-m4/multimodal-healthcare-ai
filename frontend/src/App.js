import React, { useState } from 'react';
import './App.css';
import Dashboard from './pages/Dashboard';
import MentalHealthPage from './pages/MentalHealthPage';
import SepsisPage from './pages/SepsisPage';
import TumorPage from './pages/TumorPage';
import RiskScorePage from './pages/RiskScorePage';
import Sidebar from './components/Sidebar';
import Header from './components/Header';

function App() {
  const [activePage, setActivePage] = useState('dashboard');

  const renderPage = () => {
    switch (activePage) {
      case 'dashboard': return <Dashboard />;
      case 'mental-health': return <MentalHealthPage />;
      case 'sepsis': return <SepsisPage />;
      case 'tumor': return <TumorPage />;
      case 'risk-score': return <RiskScorePage />;
      default: return <Dashboard />;
    }
  };

  return (
    <div className="App">
      <Header />
      <div className="app-body">
        <Sidebar activePage={activePage} setActivePage={setActivePage} />
        <main className="main-content">
          {renderPage()}
        </main>
      </div>
    </div>
  );
}

export default App;
