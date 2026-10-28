import React from 'react';
import { Activity, Table, History, ShieldCheck, ArrowRight } from './Icons';

export default function Sidebar({
  activeTab,
  setActiveTab,
  onOpenHistory,
  onNavigateHome,
  serverStatus,
  isRunning,
}) {
  return (
    <aside style={{
      width: '84px',
      backgroundColor: '#111625',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      justifyContent: 'space-between',
      padding: '24px 0',
      borderTopLeftRadius: '28px',
      borderBottomLeftRadius: '28px',
      flexShrink: 0,
      zIndex: 10,
    }}>
      {/* Top Brand Logo (Image 3 Style) */}
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '20px' }}>
        <div
          onClick={onNavigateHome}
          title="Return to Landing Page"
          style={{
            width: '44px',
            height: '44px',
            borderRadius: '14px',
            background: 'linear-gradient(135deg, #2563eb 0%, #06b6d4 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            cursor: 'pointer',
            boxShadow: '0 8px 16px rgba(37, 99, 235, 0.3)',
          }}
        >
          <ShieldCheck size={22} color="#ffffff" />
        </div>

        {/* Navigation Icon List */}
        <nav style={{ display: 'flex', flexDirection: 'column', gap: '14px', marginTop: '16px' }}>
          {/* Dashboard / Pipeline Console */}
          <div style={{ position: 'relative', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <button
              onClick={() => setActiveTab('dashboard')}
              title="Pipeline Console"
              style={{
                width: '48px',
                height: '48px',
                borderRadius: '16px',
                background: activeTab === 'dashboard' ? '#232c45' : 'transparent',
                border: 'none',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: activeTab === 'dashboard' ? '#ffffff' : '#64748b',
                cursor: 'pointer',
                transition: 'all 0.18s ease',
              }}
            >
              <Activity size={22} color={activeTab === 'dashboard' ? '#ffffff' : '#94a3b8'} />
            </button>
            {activeTab === 'dashboard' && (
              <span style={{
                position: 'absolute',
                right: '4px',
                width: '5px',
                height: '5px',
                borderRadius: '50%',
                backgroundColor: '#38bdf8',
              }} />
            )}
          </div>

          {/* Verified Plates Gallery */}
          <div style={{ position: 'relative', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <button
              onClick={() => setActiveTab('results')}
              title="Verified Plates Gallery"
              style={{
                width: '48px',
                height: '48px',
                borderRadius: '16px',
                background: activeTab === 'results' ? '#232c45' : 'transparent',
                border: 'none',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: activeTab === 'results' ? '#ffffff' : '#64748b',
                cursor: 'pointer',
                transition: 'all 0.18s ease',
              }}
            >
              <Table size={22} color={activeTab === 'results' ? '#ffffff' : '#94a3b8'} />
            </button>
            {activeTab === 'results' && (
              <span style={{
                position: 'absolute',
                right: '4px',
                width: '5px',
                height: '5px',
                borderRadius: '50%',
                backgroundColor: '#38bdf8',
              }} />
            )}
          </div>

          {/* Historical Runs */}
          <button
            onClick={onOpenHistory}
            title="Execution History"
            style={{
              width: '48px',
              height: '48px',
              borderRadius: '16px',
              background: 'transparent',
              border: 'none',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#94a3b8',
              cursor: 'pointer',
              transition: 'all 0.18s ease',
            }}
          >
            <History size={22} color="#94a3b8" />
          </button>
        </nav>
      </div>

      {/* Bottom Status / Device / Back Home */}
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '14px' }}>
        {/* Device Chip */}
        <div
          title={`Target Device: ${serverStatus?.device?.toUpperCase() || 'CPU'}`}
          style={{
            fontSize: '0.62rem',
            fontFamily: 'var(--font-mono)',
            fontWeight: 700,
            color: '#94a3b8',
            background: '#1c2438',
            padding: '3px 7px',
            borderRadius: '6px',
          }}
        >
          {serverStatus?.device?.toUpperCase() || 'CPU'}
        </div>

        {/* Live Status Indicator */}
        <div
          title={isRunning ? 'Pipeline Active' : (serverStatus?.status === 'online' ? 'System Ready' : 'Backend Offline')}
          style={{
            width: '10px',
            height: '10px',
            borderRadius: '50%',
            backgroundColor: isRunning ? '#3b82f6' : (serverStatus?.status === 'online' ? '#10b981' : '#ef4444'),
            boxShadow: isRunning ? '0 0 8px #3b82f6' : (serverStatus?.status === 'online' ? '0 0 8px #10b981' : 'none'),
          }}
        />

        {/* Back to Project Landing Page */}
        <button
          onClick={onNavigateHome}
          title="Return to Project Overview"
          style={{
            width: '38px',
            height: '38px',
            borderRadius: '12px',
            background: '#1c2438',
            border: 'none',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: '#94a3b8',
            cursor: 'pointer',
            transition: 'background 0.15s ease',
          }}
        >
          <ArrowRight size={16} color="#94a3b8" style={{ transform: 'rotate(180deg)' }} />
        </button>
      </div>
    </aside>
  );
}
