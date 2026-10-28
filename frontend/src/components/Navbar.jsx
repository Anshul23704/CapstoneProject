import React from 'react';
import { ShieldCheck, History, Table, Activity } from './Icons';

export default function Navbar({
  activeTab,
  setActiveTab,
  serverStatus,
  isRunning,
  onOpenHistory,
  onNavigateHome,
}) {
  return (
    <header className="card-panel" style={{
      margin: '16px 20px 16px',
      padding: '12px 20px',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      flexWrap: 'wrap',
      gap: '12px',
    }}>
      {/* Brand Identity / Home Navigation */}
      <div
        onClick={onNavigateHome}
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '12px',
          cursor: 'pointer',
        }}
        title="Return to Project Overview"
      >
        <div style={{
          width: '36px',
          height: '36px',
          borderRadius: 'var(--radius-sm)',
          background: 'var(--bg-surface-elevated)',
          border: '1px solid var(--border-default)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}>
          <ShieldCheck size={20} color="var(--accent-primary)" />
        </div>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <h1 style={{
              fontSize: '1.05rem',
              fontWeight: 700,
              color: 'var(--text-primary)',
              letterSpacing: '-0.01em',
            }}>
              Automotive Entity Recognition
            </h1>
            <span className="status-badge status-badge-blue" style={{ fontSize: '0.65rem' }}>
              PW26_NVP_03
            </span>
          </div>
          <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Multi-Frame Intelligence for Robust Vehicle Recognition
          </p>
        </div>
      </div>

      {/* Center Nav Tabs */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        background: 'var(--bg-input)',
        padding: '3px',
        borderRadius: 'var(--radius-sm)',
        border: '1px solid var(--border-subtle)',
        gap: '4px',
      }}>
        <button
          className={`btn ${activeTab === 'dashboard' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveTab('dashboard')}
          style={{ padding: '6px 14px', fontSize: '0.8rem', border: 'none' }}
        >
          <Activity size={14} />
          Pipeline Console
        </button>
        <button
          className={`btn ${activeTab === 'results' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveTab('results')}
          style={{ padding: '6px 14px', fontSize: '0.8rem', border: 'none' }}
        >
          <Table size={14} />
          Verified Plates
        </button>
        <button
          className="btn btn-secondary"
          onClick={onOpenHistory}
          style={{ padding: '6px 14px', fontSize: '0.8rem', border: 'none' }}
        >
          <History size={14} />
          Run History
        </button>
      </div>

      {/* Right Telemetry & Status Badges */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        <button
          className="btn btn-secondary"
          onClick={onNavigateHome}
          style={{ padding: '5px 10px', fontSize: '0.75rem' }}
          title="Return to project introduction and scope"
        >
          Project Overview
        </button>

        <span className="status-badge status-badge-slate">
          {serverStatus?.device?.toUpperCase() || 'CPU'}
        </span>

        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '7px',
          padding: '5px 10px',
          borderRadius: 'var(--radius-sm)',
          background: 'var(--bg-input)',
          border: '1px solid var(--border-subtle)',
        }}>
          <span className={`status-dot ${isRunning ? 'busy' : (serverStatus?.status === 'online' ? 'active' : 'idle')}`} />
          <span style={{ fontSize: '0.75rem', fontWeight: 600, color: isRunning ? 'var(--accent-primary)' : (serverStatus?.status === 'online' ? 'var(--emerald)' : 'var(--text-muted)') }}>
            {isRunning ? 'PIPELINE ACTIVE' : (serverStatus?.status === 'online' ? 'SYSTEM READY' : 'OFFLINE')}
          </span>
        </div>
      </div>
    </header>
  );
}
