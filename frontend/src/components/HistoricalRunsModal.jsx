import React from 'react';
import { X, History, Video, Eye, Film } from './Icons';

export default function HistoricalRunsModal({
  runs,
  currentRunId,
  onSelectRun,
  onClose,
  onPlayVideo,
}) {
  return (
    <div className="modal-overlay" onClick={onClose}>
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{ padding: '28px', maxWidth: '860px', backgroundColor: '#ffffff' }}
      >
        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1px solid #e2e8f0', paddingBottom: '16px', marginBottom: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div style={{
              width: '36px',
              height: '36px',
              borderRadius: '10px',
              background: '#eff6ff',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#2563eb',
            }}>
              <History size={20} />
            </div>
            <div>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#0f172a' }}>
                Historical Pipeline Executions
              </h3>
              <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '2px' }}>
                Browse past ALPR pipeline outputs and verified artifacts from output/
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            style={{
              background: '#f1f5f9',
              border: 'none',
              borderRadius: '50%',
              width: '32px',
              height: '32px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#64748b',
              cursor: 'pointer',
            }}
          >
            <X size={16} />
          </button>
        </div>

        {/* Runs List */}
        {(!runs || runs.length === 0) ? (
          <div style={{ padding: '40px 20px', textAlign: 'center', color: '#94a3b8' }}>
            No past runs discovered in output/ directory.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', maxHeight: '520px', overflowY: 'auto' }}>
            {runs.map((r) => {
              const isSelected = r.run_id === currentRunId;

              return (
                <div
                  key={r.run_id}
                  style={{
                    backgroundColor: isSelected ? '#eff6ff' : '#f8fafc',
                    border: `1px solid ${isSelected ? '#93c5fd' : '#e2e8f0'}`,
                    borderRadius: '14px',
                    padding: '14px 18px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: '12px',
                    transition: 'all 0.15s ease',
                  }}
                >
                  {/* Left: ID & Timestamp */}
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <span className="status-badge status-badge-blue" style={{ fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>
                        {r.run_id}
                      </span>
                      {isSelected && (
                        <span className="status-badge status-badge-emerald" style={{ fontSize: '0.7rem' }}>
                          ACTIVE
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '4px' }}>
                      Executed: {r.created_at}
                    </div>
                  </div>

                  {/* Middle: Metrics Chips */}
                  <div style={{ display: 'flex', alignItems: 'center', gap: '18px' }}>
                    <div style={{ textAlign: 'center' }}>
                      <div style={{ fontSize: '0.65rem', color: '#94a3b8', textTransform: 'uppercase', fontWeight: 600 }}>VEHICLES</div>
                      <div style={{ fontSize: '0.95rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color: '#059669' }}>
                        {r.vehicles_verified}
                      </div>
                    </div>

                    <div style={{ textAlign: 'center' }}>
                      <div style={{ fontSize: '0.65rem', color: '#94a3b8', textTransform: 'uppercase', fontWeight: 600 }}>FRAMES</div>
                      <div style={{ fontSize: '0.95rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color: '#0f172a' }}>
                        {r.total_frames || 'N/A'}
                      </div>
                    </div>

                    {r.has_video && (
                      <span className="status-badge status-badge-slate" style={{ fontSize: '0.72rem' }}>
                        <Film size={12} color="#2563eb" /> VIDEO READY
                      </span>
                    )}
                  </div>

                  {/* Right: Actions */}
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    {r.has_video && onPlayVideo && (
                      <button
                        className="btn btn-secondary"
                        onClick={() => onPlayVideo(r.run_id, r.video_url)}
                        style={{ padding: '7px 14px', fontSize: '0.78rem' }}
                      >
                        <Video size={14} color="#2563eb" />
                        Video
                      </button>
                    )}

                    <button
                      className="btn btn-primary"
                      onClick={() => {
                        onSelectRun(r.run_id);
                        onClose();
                      }}
                      style={{ padding: '7px 16px', fontSize: '0.78rem' }}
                    >
                      <Eye size={14} />
                      Load Results
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
