import React from 'react';
import { X, Hash, Eye } from './Icons';
import { resolveApiUrl } from '../api';

export default function DualCropInspectorModal({ plate, onClose }) {
  if (!plate) return null;

  const confPercent = Math.round((plate.confidence || 0) * 100);
  const isHighConf = (plate.confidence || 0) >= 0.85;

  const contextUrl = resolveApiUrl(plate.crop_url || plate.context_image);
  const plateUrl = resolveApiUrl(plate.plate_crop_url || plate.plate_crop);
  const bilateralUrl = resolveApiUrl(plate.plate_bilateral_url || plate.plate_bilateral);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{ padding: '28px', maxWidth: '960px', width: '92%', backgroundColor: '#ffffff', borderRadius: '24px' }}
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
              <Eye size={20} />
            </div>
            <div>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#0f172a' }}>
                Vehicle & Plate Crop Inspection
              </h3>
              <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '2px' }}>
                Spatial IoA contextual alignment & neural OCR crop verification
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

        {/* 3-Column Inspection Grid: Context ROI vs Plate Crop vs Bilateral Plate Crop */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '16px', marginBottom: '20px' }}>
          {/* 1. Full Vehicle Context */}
          <div style={{
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
            borderRadius: '16px',
            padding: '16px',
            display: 'flex',
            flexDirection: 'column',
            gap: '10px',
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#475569', textTransform: 'uppercase' }}>
                Vehicle Context ROI
              </span>
              <span className="status-badge status-badge-blue" style={{ fontSize: '0.68rem' }}>YOLOv11</span>
            </div>
            <div style={{
              width: '100%',
              height: '180px',
              borderRadius: '10px',
              background: '#ffffff',
              border: '1px solid #cbd5e1',
              overflow: 'hidden',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}>
              {contextUrl ? (
                <img
                  src={contextUrl}
                  alt="Vehicle Context"
                  style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                  onError={(e) => { e.currentTarget.style.display = 'none'; e.currentTarget.nextSibling.style.display = 'block'; }}
                />
              ) : null}
              <span style={{ fontSize: '0.8rem', color: '#94a3b8', display: contextUrl ? 'none' : 'block' }}>
                Context Crop Unavailable
              </span>
            </div>
            <span style={{ fontSize: '0.72rem', color: '#94a3b8', textAlign: 'center' }}>
              Extracted via YOLOv11 & BoT-SORT
            </span>
          </div>

          {/* 2. License Plate Crop (Raw) */}
          <div style={{
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
            borderRadius: '16px',
            padding: '16px',
            display: 'flex',
            flexDirection: 'column',
            gap: '10px',
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#475569', textTransform: 'uppercase' }}>
                Extracted Plate Crop
              </span>
              <span className="status-badge status-badge-slate" style={{ fontSize: '0.68rem' }}>RAW ROI</span>
            </div>
            <div style={{
              width: '100%',
              height: '180px',
              borderRadius: '10px',
              background: '#ffffff',
              border: '1px solid #cbd5e1',
              overflow: 'hidden',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: '12px',
            }}>
              {plateUrl ? (
                <img
                  src={plateUrl}
                  alt="Plate Crop"
                  style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
                  onError={(e) => { e.currentTarget.style.display = 'none'; e.currentTarget.nextSibling.style.display = 'block'; }}
                />
              ) : null}
              <div style={{ display: plateUrl ? 'none' : 'block' }}>
                <div className="license-plate-badge" style={{ transform: 'scale(1.05)' }}>
                  <div className="hsrp-strip">
                    <div className="chakra" />
                    <span>IND</span>
                  </div>
                  <div className="plate-text">{plate.license_plate || 'UNKNOWN'}</div>
                </div>
              </div>
            </div>
            <span style={{ fontSize: '0.72rem', color: '#94a3b8', textAlign: 'center' }}>
              Padded bounding box localization
            </span>
          </div>

          {/* 3. Bilateral Filtered Plate Crop */}
          <div style={{
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
            borderRadius: '16px',
            padding: '16px',
            display: 'flex',
            flexDirection: 'column',
            gap: '10px',
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#475569', textTransform: 'uppercase' }}>
                Bilateral Plate Crop
              </span>
              <span className="status-badge status-badge-emerald" style={{ fontSize: '0.68rem' }}>ENHANCED</span>
            </div>
            <div style={{
              width: '100%',
              height: '180px',
              borderRadius: '10px',
              background: '#ffffff',
              border: '1px solid #cbd5e1',
              overflow: 'hidden',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: '12px',
            }}>
              {bilateralUrl ? (
                <img
                  src={bilateralUrl}
                  alt="Bilateral Plate Crop"
                  style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
                  onError={(e) => { e.currentTarget.style.display = 'none'; e.currentTarget.nextSibling.style.display = 'block'; }}
                />
              ) : null}
              <div style={{ display: bilateralUrl ? 'none' : 'block' }}>
                <div className="license-plate-badge" style={{ transform: 'scale(1.05)' }}>
                  <div className="hsrp-strip">
                    <div className="chakra" />
                    <span>IND</span>
                  </div>
                  <div className="plate-text">{plate.license_plate || 'UNKNOWN'}</div>
                </div>
              </div>
            </div>
            <span style={{ fontSize: '0.72rem', color: '#94a3b8', textAlign: 'center' }}>
              Bilateral edge enhancement for TrOCR
            </span>
          </div>
        </div>

        {/* Details Footer */}
        <div style={{
          background: '#f8fafc',
          border: '1px solid #e2e8f0',
          borderRadius: '16px',
          padding: '16px 20px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '14px',
        }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <span className="status-badge status-badge-slate">
                <Hash size={11} /> TRACK #{plate.track_id}
              </span>
              {plate.frame_number !== undefined && (
                <span className="status-badge status-badge-slate" style={{ fontFamily: 'var(--font-mono)' }}>
                  FRAME {plate.frame_number}
                </span>
              )}
              <span className={`status-badge ${isHighConf ? 'status-badge-emerald' : 'status-badge-amber'}`}>
                {confPercent}% CONFIDENCE
              </span>
              <span className="status-badge status-badge-emerald">
                SYNTAX VALID
              </span>
            </div>
            <div style={{ fontSize: '0.76rem', color: '#64748b', marginTop: '6px' }}>
              Multi-frame temporal fusion consensus • {plate.timestamp ? `Timestamp: ${plate.timestamp}` : 'Real-time detection'}
            </div>
          </div>

          {/* Big HSRP License Plate Render */}
          <div className="license-plate-badge">
            <div className="hsrp-strip">
              <div className="chakra" />
              <span>IND</span>
            </div>
            <div className="plate-text">{plate.license_plate || 'UNKNOWN'}</div>
          </div>
        </div>
      </div>
    </div>
  );
}
