import React from 'react';
import { ShieldCheck, Eye, Hash, Activity } from './Icons';
import { resolveApiUrl } from '../api';

export default function LivePlateTicker({ plates, isRunning, pipelineStatus, onSelectPlate }) {
  const isStreaming = isRunning || pipelineStatus === 'running';

  if (!plates || plates.length === 0) {
    return (
      <section className="card-panel" style={{ padding: '24px', backgroundColor: '#ffffff' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <ShieldCheck size={18} color="#059669" />
            <h2 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a' }}>
              Live Recognition Feed
            </h2>
          </div>
          <span className={`status-badge ${isStreaming ? 'status-badge-blue' : 'status-badge-slate'}`}>
            {isStreaming ? (
              <>
                <span className="pulsing-dot" /> STREAMING ACTIVE
              </>
            ) : (
              'STANDBY'
            )}
          </span>
        </div>
        <div style={{
          padding: '32px 20px',
          textAlign: 'center',
          background: '#f8fafc',
          borderRadius: '16px',
          border: '1px solid #e2e8f0',
        }}>
          <p style={{ fontSize: '0.88rem', fontWeight: 600, color: '#475569' }}>
            {isStreaming
              ? 'Analyzing video frames... Real-time vehicle plate cards will appear here as tracks are finalized.'
              : 'No live recognition events in stream. Start execution on footage to see incremental plate detections.'}
          </p>
          <p style={{ fontSize: '0.78rem', color: '#94a3b8', marginTop: '4px' }}>
            Each card displays track ID, recognized plate text, confidence score, frame index, and cropped ROI.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section className="card-panel" style={{ padding: '24px', backgroundColor: '#ffffff', animation: 'fadeIn 0.2s ease-out' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '16px', flexWrap: 'wrap', gap: '10px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <ShieldCheck size={18} color="#059669" />
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a' }}>
            Live Recognition Feed ({plates.length} vehicles detected)
          </h2>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span className={`status-badge ${isStreaming ? 'status-badge-emerald' : 'status-badge-slate'}`}>
            {isStreaming ? (
              <>
                <Activity size={12} color="#059669" /> LIVE STREAMING
              </>
            ) : (
              pipelineStatus === 'stopped' ? 'STREAM STOPPED' : 'STREAM FINISHED'
            )}
          </span>
        </div>
      </div>

      {/* Grid of incremental plate cards */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))',
        gap: '14px',
        maxHeight: '360px',
        overflowY: 'auto',
        paddingRight: '4px',
      }}>
        {plates.map((p, idx) => {
          const rawConf = p.confidence !== undefined ? p.confidence : (p.Confidence !== undefined ? parseFloat(p.Confidence) : 0);
          const confPercent = Math.round(rawConf * 100);
          const isHighConf = rawConf >= 0.70;
          const trackId = p.track_id !== undefined ? p.track_id : p.Track_ID;
          const plateText = p.license_plate || p.License_Plate || 'UNKNOWN';
          const frameNum = p.frame_number !== undefined ? p.frame_number : p.Frame_Number;
          
          const cropUrl = resolveApiUrl(p.plate_crop_url || p.plate_bilateral_url || p.plate_crop || p.plate_bilateral || p.crop_url || p.context_image);

          return (
            <div
              key={`${trackId}-${frameNum || idx}`}
              onClick={() => onSelectPlate && onSelectPlate(p)}
              style={{
                backgroundColor: '#ffffff',
                border: '1px solid #e2e8f0',
                borderRadius: '16px',
                padding: '14px',
                cursor: 'pointer',
                transition: 'all 0.18s ease',
                display: 'flex',
                flexDirection: 'column',
                gap: '10px',
                boxShadow: '0 2px 8px rgba(0,0,0,0.03)',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = '#2563eb';
                e.currentTarget.style.boxShadow = '0 6px 16px rgba(37, 99, 235, 0.08)';
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = '#e2e8f0';
                e.currentTarget.style.boxShadow = '0 2px 8px rgba(0,0,0,0.03)';
              }}
            >
              {/* Top row: Track & Conf */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="status-badge status-badge-slate" style={{ fontSize: '0.72rem' }}>
                  <Hash size={11} /> TRACK #{trackId}
                </span>

                <span className={`status-badge ${isHighConf ? 'status-badge-emerald' : 'status-badge-amber'}`} style={{ fontSize: '0.72rem' }}>
                  {confPercent}% CONF
                </span>
              </div>

              {/* Crop Thumbnail (Plate or Context Preview) */}
              {cropUrl ? (
                <div style={{
                  width: '100%',
                  height: '64px',
                  borderRadius: '8px',
                  backgroundColor: '#f8fafc',
                  border: '1px solid #e2e8f0',
                  overflow: 'hidden',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  padding: '4px',
                }}>
                  <img
                    src={cropUrl}
                    alt={`Track ${trackId} Crop`}
                    style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }}
                    onError={(e) => { e.currentTarget.style.display = 'none'; }}
                  />
                </div>
              ) : null}

              {/* Indian HSRP License Plate Render */}
              <div style={{ display: 'flex', justifyContent: 'center', margin: '2px 0' }}>
                <div className="license-plate-badge" style={{ height: '32px' }}>
                  <div className="hsrp-strip" style={{ fontSize: '0.52rem', padding: '0 5px' }}>
                    <div className="chakra" style={{ width: '6px', height: '6px' }} />
                    <span>IND</span>
                  </div>
                  <div className="plate-text" style={{ fontSize: '0.92rem' }}>
                    {plateText}
                  </div>
                </div>
              </div>

              {/* Sub-info: Frame & Inspect */}
              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                fontSize: '0.74rem',
                color: '#64748b',
                borderTop: '1px solid #f1f5f9',
                paddingTop: '8px',
              }}>
                <span style={{ fontFamily: 'var(--font-mono)' }}>
                  Frame {frameNum !== undefined ? frameNum : '--'}
                </span>

                <span style={{ display: 'flex', alignItems: 'center', gap: '4px', color: '#2563eb', fontWeight: 600 }}>
                  <Eye size={12} /> Inspect ROI
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
