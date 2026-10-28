import React from 'react';
import { Play, StopCircle, Video } from './Icons';

export default function DashboardHeader({
  activeTab,
  setActiveTab,
  videos,
  selectedVideo,
  setSelectedVideo,
  isRunning,
  isStopping,
  onStartPipeline,
  onStopPipeline,
  currentRunId,
  hasOutputVideo,
  onOpenVideoPlayer,
}) {
  return (
    <header style={{
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      flexWrap: 'wrap',
      gap: '16px',
      marginBottom: '24px',
    }}>
      {/* Title & Subtitle */}
      <div>
        <h1 style={{
          fontSize: '1.75rem',
          fontWeight: 800,
          color: '#0f172a',
          letterSpacing: '-0.025em',
        }}>
          {activeTab === 'dashboard' ? 'Pipeline Console' : 'Verified Plates'}
        </h1>
        <p style={{ fontSize: '0.82rem', color: '#64748b', marginTop: '2px' }}>
          {activeTab === 'dashboard'
            ? 'Neural Vision & Multi-Frame Temporal Recognition Pipeline'
            : 'Audited high-confidence license plate records and vehicle RoI crops'}
        </p>
      </div>

      {/* Middle & Right Controls (Image 3 Style) */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
        {/* Source Footage Selector Pill (Like Facebook link pill in Image 3) */}
        {activeTab === 'dashboard' && (
          <div style={{
            display: 'flex',
            alignItems: 'center',
            background: '#ffffff',
            border: '1px solid #e2e8f0',
            borderRadius: '999px',
            padding: '4px 14px 4px 12px',
            boxShadow: '0 2px 6px rgba(0,0,0,0.03)',
            gap: '8px',
          }}>
            <span style={{
              width: '8px',
              height: '8px',
              borderRadius: '50%',
              backgroundColor: '#2563eb',
            }} />
            <select
              value={selectedVideo || ''}
              onChange={(e) => setSelectedVideo(e.target.value)}
              disabled={isRunning}
              style={{
                border: 'none',
                background: 'transparent',
                fontSize: '0.82rem',
                fontWeight: 600,
                color: '#1e293b',
                outline: 'none',
                cursor: isRunning ? 'not-allowed' : 'pointer',
                fontFamily: 'var(--font-sans)',
              }}
            >
              {videos.length === 0 && <option value="">No videos found</option>}
              {videos.map((vid) => (
                <option key={vid.path} value={vid.path}>
                  {vid.name} ({vid.size_mb} MB)
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Current Run Tag */}
        {currentRunId && (
          <div style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            background: '#ffffff',
            border: '1px solid #e2e8f0',
            borderRadius: '999px',
            padding: '6px 12px',
            fontSize: '0.75rem',
            fontFamily: 'var(--font-mono)',
            fontWeight: 600,
            color: '#475569',
            boxShadow: '0 2px 6px rgba(0,0,0,0.03)',
          }}>
            <span>RUN:</span>
            <span style={{ color: '#2563eb' }}>{currentRunId}</span>
          </div>
        )}

        {/* Output Video Button */}
        {hasOutputVideo && (
          <button
            className="btn btn-secondary"
            onClick={onOpenVideoPlayer}
            style={{ padding: '8px 16px', fontSize: '0.82rem' }}
          >
            <Video size={15} color="#2563eb" />
            <span>Output Video</span>
          </button>
        )}

        {/* Primary Action Button (Matches Dark Pill in Image 3) */}
        {activeTab === 'dashboard' && (
          !isRunning ? (
            <button
              className="btn btn-primary"
              onClick={onStartPipeline}
              disabled={!selectedVideo}
              style={{
                padding: '9px 20px',
                fontSize: '0.85rem',
                borderRadius: '999px',
                boxShadow: '0 4px 12px rgba(15, 23, 42, 0.12)',
              }}
            >
              <Play size={15} />
              <span>Start Pipeline</span>
            </button>
          ) : (
            <button
              className="btn btn-danger"
              onClick={onStopPipeline}
              disabled={isStopping}
              style={{
                padding: '9px 20px',
                fontSize: '0.85rem',
                borderRadius: '999px',
                opacity: isStopping ? 0.7 : 1,
                cursor: isStopping ? 'not-allowed' : 'pointer',
              }}
            >
              <StopCircle size={15} />
              <span>{isStopping ? 'Stopping...' : 'Stop Execution'}</span>
            </button>
          )
        )}
      </div>
    </header>
  );
}
