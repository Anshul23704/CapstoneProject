import React from 'react';
import { X, Video, DownloadCloud } from './Icons';
import { resolveApiUrl } from '../api';

export default function VideoPlayerModal({ runId, videoUrl, onClose }) {
  if (!videoUrl) return null;

  const fullUrl = resolveApiUrl(videoUrl);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{ padding: '28px', maxWidth: '920px', backgroundColor: '#ffffff' }}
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
              <Video size={20} />
            </div>
            <div>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#0f172a' }}>
                Annotated Pipeline Video Output
              </h3>
              <span className="status-badge status-badge-blue" style={{ marginTop: '4px' }}>
                RUN: {runId}
              </span>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <a
              href={fullUrl}
              download={`annotated_output_${runId}.mp4`}
              className="btn btn-secondary"
              style={{ padding: '8px 14px', fontSize: '0.82rem' }}
            >
              <DownloadCloud size={14} color="#2563eb" /> Download MP4
            </a>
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
        </div>

        {/* Video Player */}
        <div style={{
          backgroundColor: '#0f172a',
          borderRadius: '16px',
          overflow: 'hidden',
          boxShadow: '0 10px 30px rgba(15, 23, 42, 0.15)',
        }}>
          <video
            controls
            autoPlay
            style={{ width: '100%', maxHeight: '520px', display: 'block' }}
            src={fullUrl}
          >
            Your browser does not support the video tag.
          </video>
        </div>

        <p style={{ fontSize: '0.78rem', color: '#94a3b8', marginTop: '14px', textAlign: 'center' }}>
          Rendered tracking boxes • Plate RoI localization • TrOCR hypothesis verification
        </p>
      </div>
    </div>
  );
}
