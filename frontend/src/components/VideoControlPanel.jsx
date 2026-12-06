import React, { useState, useRef } from 'react';
import { Play, StopCircle, UploadCloud, Film, Video, CheckCircle, AlertTriangle } from './Icons';
import { API_BASE } from '../api';

export default function VideoControlPanel({
  videos,
  selectedVideo,
  setSelectedVideo,
  isRunning,
  isStopping,
  onStartPipeline,
  onStopPipeline,
  onVideoUploaded,
  currentRunId,
  hasOutputVideo,
  onOpenVideoPlayer,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState(null);
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = async (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      await handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = async (e) => {
    if (e.target.files && e.target.files.length > 0) {
      await handleFileUpload(e.target.files[0]);
    }
  };

  const handleFileUpload = async (file) => {
    if (!file) return;
    const validExtensions = ['.mp4', '.avi', '.mkv', '.mov'];
    const hasValidExt = validExtensions.some((ext) => file.name.toLowerCase().endsWith(ext));
    if (!hasValidExt) {
      setUploadMsg({ type: 'error', text: 'Invalid file format. Supported: MP4, AVI, MKV, MOV.' });
      return;
    }

    setUploading(true);
    setUploadMsg(null);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const resp = await fetch(`${API_BASE}/api/upload`, {
        method: 'POST',
        body: formData,
      });
      const data = await resp.json();
      if (resp.ok) {
        setUploadMsg({ type: 'success', text: `Uploaded "${data.filename}" (${data.size_mb} MB)` });
        if (onVideoUploaded) {
          onVideoUploaded(data.path);
        }
      } else {
        setUploadMsg({ type: 'error', text: data.detail || 'Upload failed' });
      }
    } catch (err) {
      setUploadMsg({ type: 'error', text: `Upload error: ${err.message}` });
    } finally {
      setUploading(false);
    }
  };

  return (
    <section className="card-panel" style={{ padding: '24px 28px', backgroundColor: '#ffffff' }}>
      {/* Card Header with Tinted Icon Badge */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '20px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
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
            <Film size={20} />
          </div>
          <div>
            <h2 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#0f172a', letterSpacing: '-0.02em' }}>
              Video Input & Pipeline Execution
            </h2>
            <p style={{ fontSize: '0.8rem', color: '#64748b' }}>
              Select existing dashcam footage or drop new test video to process
            </p>
          </div>
        </div>

        {selectedVideo && (
          <span className="status-badge status-badge-blue" style={{ fontSize: '0.74rem' }}>
            READY TO RUN
          </span>
        )}
      </div>

      {/* Main Form: Dropdown & Drag-Drop Box */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '22px', alignItems: 'center' }}>
        {/* Left: Video Dropdown & Action */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.82rem', fontWeight: 600, color: '#334155', marginBottom: '6px' }}>
              Source Footage
            </label>
            <select
              value={selectedVideo || ''}
              onChange={(e) => setSelectedVideo(e.target.value)}
              disabled={isRunning}
              style={{
                width: '100%',
                padding: '11px 14px',
                background: '#f8fafc',
                color: '#0f172a',
                border: '1px solid #cbd5e1',
                borderRadius: '12px',
                fontSize: '0.86rem',
                fontWeight: 500,
                outline: 'none',
                cursor: isRunning ? 'not-allowed' : 'pointer',
              }}
            >
              {videos.length === 0 && <option value="">No videos in dataset/ or input/</option>}
              {videos.map((vid) => (
                <option key={vid.path} value={vid.path}>
                  [{vid.folder.toUpperCase()}] {vid.name} ({vid.size_mb} MB)
                </option>
              ))}
            </select>
          </div>

          {/* Action Buttons with Colorful Focus */}
          <div style={{ display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap' }}>
            {!isRunning ? (
              <button
                className="btn btn-primary"
                onClick={onStartPipeline}
                disabled={!selectedVideo}
                style={{
                  flex: 1,
                  padding: '12px 24px',
                  fontSize: '0.92rem',
                  fontWeight: 700,
                  background: '#2563eb',
                  boxShadow: '0 4px 16px rgba(37, 99, 235, 0.35)',
                }}
              >
                <Play size={16} />
                <span>Start Pipeline</span>
              </button>
            ) : (
              <button
                className="btn btn-danger"
                onClick={onStopPipeline}
                disabled={isStopping}
                style={{
                  flex: 1,
                  padding: '12px 24px',
                  fontSize: '0.92rem',
                  fontWeight: 700,
                  boxShadow: '0 4px 16px rgba(225, 29, 72, 0.35)',
                  opacity: isStopping ? 0.7 : 1,
                  cursor: isStopping ? 'not-allowed' : 'pointer',
                }}
              >
                <StopCircle size={16} />
                <span>{isStopping ? 'Stopping...' : 'Stop Execution'}</span>
              </button>
            )}

            {hasOutputVideo && (
              <button
                className="btn btn-secondary"
                onClick={onOpenVideoPlayer}
                style={{
                  padding: '12px 18px',
                  fontSize: '0.86rem',
                  borderColor: '#bfdbfe',
                  color: '#1d4ed8',
                  background: '#f0f7ff',
                }}
                title="View annotated bounding box video"
              >
                <Video size={16} color="#2563eb" />
                <span>View Output MP4</span>
              </button>
            )}
          </div>

          {!hasOutputVideo && (
            <p style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '10px' }}>
              Note: Annotated MP4 video rendering (Stage 10) is currently disabled in this build.
            </p>
          )}
        </div>

        {/* Right: Drag-Drop Upload Zone */}
        <div>
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current && fileInputRef.current.click()}
            style={{
              minHeight: '120px',
              border: `2px dashed ${isDragging ? '#2563eb' : '#cbd5e1'}`,
              borderRadius: '16px',
              backgroundColor: isDragging ? '#eff6ff' : '#f8fbff',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
              padding: '16px',
              textAlign: 'center',
              transition: 'all 0.18s ease',
            }}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept=".mp4,.avi,.mkv,.mov"
              style={{ display: 'none' }}
            />
            <div style={{
              width: '42px',
              height: '42px',
              borderRadius: '12px',
              background: '#eff6ff',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#2563eb',
              marginBottom: '6px',
            }}>
              <UploadCloud size={24} />
            </div>
            <div style={{ fontSize: '0.86rem', fontWeight: 600, color: '#0f172a' }}>
              {uploading ? 'Uploading footage...' : 'Drop footage here or Click to Browse'}
            </div>
            <span style={{ fontSize: '0.74rem', color: '#64748b', marginTop: '3px' }}>
              Supports MP4, AVI, MKV, MOV (auto-saved to input/)
            </span>
          </div>

          {uploadMsg && (
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              marginTop: '8px',
              fontSize: '0.78rem',
              color: uploadMsg.type === 'success' ? '#059669' : '#e11d48',
              fontWeight: 500,
            }}>
              {uploadMsg.type === 'success' ? <CheckCircle size={14} /> : <AlertTriangle size={14} />}
              <span>{uploadMsg.text}</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
