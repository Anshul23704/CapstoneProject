import React from 'react';
import { Cpu, Zap, ShieldCheck, Activity } from './Icons';

const PIPELINE_STAGES = [
  { id: 1, name: 'Video Ingestion', detail: 'Decoding & frame resolution normalization' },
  { id: 2, name: 'Vehicle Detection', detail: 'YOLOv11 multi-class bounding box inference' },
  { id: 3, name: 'Object Tracking', detail: 'BoT-SORT deep visual Re-ID association' },
  { id: 4, name: 'Plate Localization', detail: 'Spatial license plate RoI extraction' },
  { id: 5, name: 'Bilateral & CLAHE', detail: 'Adaptive contrast enhancement & denoising' },
  { id: 6, name: 'TrOCR Recognition', detail: 'Vision-Encoder-Decoder neural transformer' },
  { id: 7, name: 'Track Buffer Queue', detail: 'Per-vehicle OCR reading hypothesis buffer' },
  { id: 8, name: 'Temporal Fusion', detail: 'Confidence-weighted character majority voting' },
  { id: 9, name: 'Syntax Verification', detail: 'Indian RTO regex & Levenshtein distance check' },
  { id: 10, name: 'Video Annotation', detail: 'Trajectory-stitched MP4 bounding box export (currently disabled)' },
];

export default function StageTelemetry({ telemetry, isRunning, pipelineStatus = 'idle' }) {
  const frame = telemetry?.frame_idx ?? telemetry?.frame ?? 0;
  const totalFrames = telemetry?.total_frames || 0;
  const percent = totalFrames > 0 ? Math.min(100, Math.round((frame / totalFrames) * 100)) : 0;
  const fps = telemetry?.fps ? Number(telemetry.fps).toFixed(1) : '0.0';
  const activeTracks = telemetry?.active_count ?? telemetry?.active_tracks ?? 0;
  const finalizedCount = telemetry?.finalized_count || 0;
  const okCount = telemetry?.fused_success ?? telemetry?.ok_count ?? 0;

  const isCompleted = pipelineStatus === 'completed' || (!isRunning && frame >= totalFrames && totalFrames > 0 && pipelineStatus !== 'stopped' && pipelineStatus !== 'error');
  const isStopped = pipelineStatus === 'stopped';
  const isError = pipelineStatus === 'error';
  const isRunningNow = isRunning && pipelineStatus === 'running';

  // Determine actual real-time status of each individual stage
  const getStageStatus = (stageId) => {
    if (stageId === 10) {
      return 'disabled';
    }

    // 1. Initial / Standby state
    if (pipelineStatus === 'idle' || (!isRunning && frame === 0 && !isCompleted && !isStopped && !isError)) {
      return 'idle';
    }

    // 2. Completed state
    if (isCompleted) {
      return 'completed';
    }

    // 3. Stopped state: Immediately stop showing active and reflect stopped/idle state
    if (isStopped) {
      if (stageId <= 2 && frame >= totalFrames && totalFrames > 0) return 'completed';
      if ((stageId === 3 || stageId === 4 || stageId === 7) && frame >= totalFrames && totalFrames > 0) return 'completed';

      if (stageId === 1 && frame > 0) return 'stopped';
      if (stageId === 2 && frame > 0) return 'stopped';
      if ((stageId === 3 || stageId === 4 || stageId === 7) && frame > 0) return 'stopped';
      if ((stageId === 5 || stageId === 6 || stageId === 8 || stageId === 9) && finalizedCount > 0) return 'stopped';
      if (stageId === 10 && frame >= totalFrames && totalFrames > 0) return 'stopped';

      return 'idle';
    }

    // 4. Failed / Error state
    if (isError) {
      if (stageId <= 2 && frame >= totalFrames && totalFrames > 0) return 'completed';
      if (stageId === 1 || (stageId === 2 && frame > 0)) return 'error';
      if ((stageId === 3 || stageId === 4 || stageId === 7) && frame > 0) return 'error';
      if ((stageId === 5 || stageId === 6 || stageId === 8 || stageId === 9) && finalizedCount > 0) return 'error';
      if (stageId === 10 && frame >= totalFrames) return 'error';
      return 'idle';
    }

    // 5. Running state: Stage transitions gated on actual execution state
    if (isRunningNow) {
      switch (stageId) {
        case 1: // Video Ingestion
          return (totalFrames > 0 && frame >= totalFrames) ? 'completed' : 'active';

        case 2: // Vehicle Detection (YOLOv11)
          if (totalFrames > 0 && frame >= totalFrames) return 'completed';
          return frame > 0 ? 'active' : 'idle';

        case 3: // Object Tracking (BoT-SORT)
          if (totalFrames > 0 && frame >= totalFrames) return 'completed';
          return (frame > 0 && activeTracks > 0) ? 'active' : 'idle';

        case 4: // Plate Localization
          if (totalFrames > 0 && frame >= totalFrames) return 'completed';
          return (frame > 0 && activeTracks > 0) ? 'active' : 'idle';

        case 5: // Bilateral & CLAHE (Crop Preprocessing)
          return finalizedCount > 0 ? 'active' : 'idle';

        case 6: // TrOCR Recognition
          return finalizedCount > 0 ? 'active' : 'idle';

        case 7: // Track Buffer Queue
          if (totalFrames > 0 && frame >= totalFrames) return 'completed';
          return activeTracks > 0 ? 'active' : 'idle';

        case 8: // Temporal Fusion
          return finalizedCount > 0 ? 'active' : 'idle';

        case 9: // Syntax Verification
          return (finalizedCount > 0 || okCount > 0) ? 'active' : 'idle';

        case 10: // Video Annotation
          return (totalFrames > 0 && frame >= totalFrames) ? 'active' : 'idle';

        default:
          return 'idle';
      }
    }

    return 'idle';
  };

  // SVG Circular Progress Ring Dimensions
  const radius = 54;
  const stroke = 9;
  const normalizedRadius = radius - stroke / 2;
  const circumference = 2 * Math.PI * normalizedRadius; // ~307.87
  const strokeDashoffset = circumference - (Math.max(0, Math.min(100, percent)) / 100) * circumference;

  return (
    <section className="card-panel" style={{ padding: '24px 28px', backgroundColor: '#ffffff' }}>
      {/* Top Header & Circular Progress Block (Image 3 Style) */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '24px',
        marginBottom: '26px',
        paddingBottom: '22px',
        borderBottom: '1px solid #f1f5f9',
      }}>
        {/* Left: Section Info & Color-Accented Metrics */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', flex: 1, minWidth: '280px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <div style={{
              width: '38px',
              height: '38px',
              borderRadius: '12px',
              background: '#eff6ff',
              border: '1px solid #bfdbfe',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#2563eb',
            }}>
              <Activity size={20} />
            </div>
            <div>
              <h2 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#0f172a', letterSpacing: '-0.02em' }}>
                10-Stage Pipeline Telemetry Flow
              </h2>
              <p style={{ fontSize: '0.8rem', color: '#64748b', marginTop: '2px' }}>
                Real-time tracking, neural OCR inference, and temporal fusion pipeline
              </p>
            </div>
          </div>

          {/* Tastefully Tinted Metric Chips Row */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
            {/* FPS Speed - Blue Tint */}
            <div style={{
              background: '#f0f7ff',
              border: '1px solid #c7dffd',
              borderRadius: '14px',
              padding: '8px 14px',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
            }}>
              <div style={{
                width: '30px',
                height: '30px',
                borderRadius: '8px',
                background: '#dbeafe',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#2563eb',
              }}>
                <Zap size={16} />
              </div>
              <div>
                <div style={{ fontSize: '0.68rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase' }}>Inference Speed</div>
                <div style={{ fontSize: '0.96rem', fontWeight: 800, color: '#1d4ed8', fontFamily: 'var(--font-mono)' }}>
                  {fps} <span style={{ fontSize: '0.72rem', color: '#60a5fa' }}>FPS</span>
                </div>
              </div>
            </div>

            {/* Active Tracks - Purple Tint */}
            <div style={{
              background: '#faf5ff',
              border: '1px solid #e9d5ff',
              borderRadius: '14px',
              padding: '8px 14px',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
            }}>
              <div style={{
                width: '30px',
                height: '30px',
                borderRadius: '8px',
                background: '#ede9fe',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#7c3aed',
              }}>
                <Cpu size={16} />
              </div>
              <div>
                <div style={{ fontSize: '0.68rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase' }}>Active Tracks</div>
                <div style={{ fontSize: '0.96rem', fontWeight: 800, color: '#6d28d9', fontFamily: 'var(--font-mono)' }}>
                  {activeTracks} <span style={{ fontSize: '0.72rem', color: '#a78bfa' }}>vehicles</span>
                </div>
              </div>
            </div>

            {/* Verified Plates - Emerald Tint */}
            <div style={{
              background: '#f0fdf4',
              border: '1px solid #bbf7d0',
              borderRadius: '14px',
              padding: '8px 14px',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
            }}>
              <div style={{
                width: '30px',
                height: '30px',
                borderRadius: '8px',
                background: '#dcfce7',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#059669',
              }}>
                <ShieldCheck size={16} />
              </div>
              <div>
                <div style={{ fontSize: '0.68rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase' }}>Verified Plates</div>
                <div style={{ fontSize: '0.96rem', fontWeight: 800, color: '#047857', fontFamily: 'var(--font-mono)' }}>
                  {okCount} <span style={{ fontSize: '0.72rem', color: '#4ade80' }}>plates</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Circular Progress Indicator (Image 3 Donut Chart) */}
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '18px',
          background: '#f8fafc',
          border: '1px solid #e2e8f0',
          borderRadius: '20px',
          padding: '16px 22px',
          boxShadow: '0 2px 8px rgba(0,0,0,0.02)',
        }}>
          {/* SVG Circular Progress Ring */}
          <div style={{ position: 'relative', width: '108px', height: '108px', flexShrink: 0 }}>
            <svg
              width="108"
              height="108"
              viewBox="0 0 108 108"
              style={{ display: 'block', transform: 'rotate(-90deg)' }}
            >
              <defs>
                <linearGradient id="circleProgressGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#2563eb" />
                  <stop offset="100%" stopColor="#06b6d4" />
                </linearGradient>
                <linearGradient id="circleCompletedGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#10b981" />
                  <stop offset="100%" stopColor="#059669" />
                </linearGradient>
                <linearGradient id="circleStoppedGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#f59e0b" />
                  <stop offset="100%" stopColor="#d97706" />
                </linearGradient>
                <linearGradient id="circleErrorGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#f43f5e" />
                  <stop offset="100%" stopColor="#e11d48" />
                </linearGradient>
              </defs>

              {/* Background Track Circle */}
              <circle
                cx="54"
                cy="54"
                r={normalizedRadius}
                fill="transparent"
                stroke="#e2e8f0"
                strokeWidth={stroke}
              />

              {/* Active Progress Circle */}
              <circle
                cx="54"
                cy="54"
                r={normalizedRadius}
                fill="transparent"
                stroke={isCompleted ? 'url(#circleCompletedGrad)' : (isStopped ? 'url(#circleStoppedGrad)' : (isError ? 'url(#circleErrorGrad)' : 'url(#circleProgressGrad)'))}
                strokeWidth={stroke}
                strokeLinecap="round"
                strokeDasharray={`${circumference} ${circumference}`}
                style={{
                  strokeDashoffset,
                  transition: 'stroke-dashoffset 0.4s cubic-bezier(0.16, 1, 0.3, 1)',
                }}
              />
            </svg>

            {/* Inner Percentage Display */}
            <div style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              pointerEvents: 'none',
            }}>
              <span style={{
                fontSize: '1.25rem',
                fontWeight: 800,
                color: isCompleted ? '#059669' : (isStopped ? '#d97706' : (isError ? '#e11d48' : '#1d4ed8')),
                lineHeight: 1,
                fontFamily: 'var(--font-mono)',
              }}>
                {percent}%
              </span>
              <span style={{
                fontSize: '0.62rem',
                color: '#64748b',
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
                marginTop: '3px',
              }}>
                {isCompleted ? 'Done' : (isStopped ? 'Stopped' : (isError ? 'Failed' : (isRunningNow ? 'Active' : 'Standby')))}
              </span>
            </div>
          </div>

          {/* Compact Frames Telemetry Label */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <span style={{ fontSize: '0.74rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.03em' }}>
              Execution Progress
            </span>
            <div style={{
              fontSize: '1.05rem',
              fontWeight: 800,
              color: '#0f172a',
              fontFamily: 'var(--font-mono)',
            }}>
              {frame} / {totalFrames > 0 ? totalFrames : '—'}
            </div>
            <span style={{ fontSize: '0.75rem', color: '#64748b' }}>
              frames processed
            </span>
            <span className={`status-badge ${isCompleted ? 'status-badge-emerald' : (isStopped ? 'status-badge-amber' : (isError ? 'status-badge-rose' : (isRunningNow ? 'status-badge-blue' : 'status-badge-slate')))}`} style={{ marginTop: '2px', width: 'fit-content' }}>
              {isCompleted ? 'COMPLETED' : (isStopped ? 'STOPPED' : (isError ? 'FAILED' : (isRunningNow ? 'PROCESSING' : 'IDLE')))}
            </span>
          </div>
        </div>
      </div>

      {/* 10-Stage Grid Cards with Tasteful Colors */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fill, minmax(210px, 1fr))',
        gap: '12px',
      }}>
        {PIPELINE_STAGES.map((stg) => {
          const status = getStageStatus(stg.id);
          const isActive = status === 'active';
          const isDone = status === 'completed';
          const isStp = status === 'stopped';
          const isErr = status === 'error';
          const isDisabled = status === 'disabled';

          let badgeClass = 'status-badge-slate';
          let dotClass = 'idle';
          let label = 'STANDBY';
          let cardBg = '#ffffff';
          let borderColor = '#e2e8f0';
          let stageNumColor = '#64748b';
          let shadow = '0 1px 3px rgba(0,0,0,0.02)';

          if (isDisabled) {
            badgeClass = 'status-badge-slate';
            dotClass = 'idle';
            label = 'DISABLED';
            cardBg = '#f8fafc';
            borderColor = '#e2e8f0';
            stageNumColor = '#94a3b8';
          } else if (isActive) {
            badgeClass = 'status-badge-blue';
            dotClass = 'busy';
            label = 'ACTIVE';
            cardBg = '#f0f7ff';
            borderColor = '#93c5fd';
            stageNumColor = '#2563eb';
            shadow = '0 4px 14px rgba(37, 99, 235, 0.12)';
          } else if (isDone) {
            badgeClass = 'status-badge-emerald';
            dotClass = 'active';
            label = 'DONE';
            cardBg = '#ffffff';
            borderColor = '#86efac';
            stageNumColor = '#059669';
          } else if (isStp) {
            badgeClass = 'status-badge-amber';
            dotClass = 'idle';
            label = 'STOPPED';
            cardBg = '#fffbeb';
            borderColor = '#fde68a';
            stageNumColor = '#d97706';
          } else if (isErr) {
            badgeClass = 'status-badge-rose';
            dotClass = 'idle';
            label = 'FAILED';
            cardBg = '#fff1f2';
            borderColor = '#fca5a5';
            stageNumColor = '#e11d48';
          }

          return (
            <div
              key={stg.id}
              style={{
                backgroundColor: cardBg,
                border: `1.5px solid ${borderColor}`,
                borderRadius: '16px',
                padding: '14px',
                transition: 'all 0.18s ease',
                boxShadow: shadow,
              }}
            >
              {/* Stage Number & Status Pill */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
                <span style={{
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  fontFamily: 'var(--font-mono)',
                  color: stageNumColor,
                  letterSpacing: '0.04em',
                }}>
                  STAGE {stg.id < 10 ? `0${stg.id}` : stg.id}
                </span>

                <span className={`status-badge ${badgeClass}`}>
                  <span className={`status-dot ${dotClass}`} />
                  <span>{label}</span>
                </span>
              </div>

              {/* Title & Short Description */}
              <div style={{ fontSize: '0.88rem', fontWeight: 700, color: '#0f172a', marginBottom: '4px' }}>
                {stg.name}
              </div>
              <div style={{ fontSize: '0.74rem', color: '#64748b', lineHeight: '1.4' }}>
                {stg.detail}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
