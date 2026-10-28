import React, { useState, useEffect, useMemo } from 'react';
import { Search, DownloadCloud, Eye, Table as TableIcon, Layers, ShieldCheck, Sparkles, Hash, Film } from './Icons';
import { resolveApiUrl, getApiBase } from '../api';

export default function ResultsGallery({
  runResults,
  currentRunId,
  onSelectPlate,
  onOpenVideoPlayer,
}) {
  const [searchTerm, setSearchTerm] = useState('');
  const [minConfidence, setMinConfidence] = useState(0);
  const [viewMode, setViewMode] = useState('table'); // 'table' | 'cards'
  const [activeSection, setActiveSection] = useState('all'); // 'all' | 'verified' | 'high_confidence'
  
  // High confidence crops fetched from backend endpoint
  const [highConfData, setHighConfData] = useState({ total: 0, items: [] });
  const [loadingHighConf, setLoadingHighConf] = useState(false);
  const [zoomImage, setZoomImage] = useState(null); // { url, title, meta }

  const rawPlates = runResults?.plates;
  const plates = useMemo(() => rawPlates || [], [rawPlates]);

  // Fetch high-confidence plate crops for current or selected run
  useEffect(() => {
    if (!currentRunId) return;
    let isMounted = true;
    setLoadingHighConf(true);

    const apiBase = getApiBase();
    fetch(`${apiBase}/api/runs/${currentRunId}/high-confidence`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        if (isMounted) {
          setHighConfData(data || { total: 0, items: [] });
          setLoadingHighConf(false);
        }
      })
      .catch((err) => {
        console.warn('Failed to load high confidence crops:', err);
        if (isMounted) {
          setHighConfData({ total: 0, items: [] });
          setLoadingHighConf(false);
        }
      });

    return () => {
      isMounted = false;
    };
  }, [currentRunId]);

  const filteredPlates = useMemo(() => {
    return plates.filter((p) => {
      const plateText = (p.license_plate || p.License_Plate || '').toLowerCase();
      const trackStr = String(p.track_id !== undefined ? p.track_id : p.Track_ID || '');
      const searchMatch = plateText.includes(searchTerm.toLowerCase()) || trackStr.includes(searchTerm);
      const conf = p.confidence !== undefined ? p.confidence : parseFloat(p.Confidence || 0);
      const confMatch = conf >= minConfidence / 100;
      return searchMatch && confMatch;
    });
  }, [plates, searchTerm, minConfidence]);

  const filteredHighConf = useMemo(() => {
    const items = highConfData.items || [];
    return items.filter((item) => {
      const plateText = (item.license_plate || '').toLowerCase();
      const trackStr = String(item.track_id || '');
      const filenameStr = (item.filename || '').toLowerCase();
      const searchMatch =
        plateText.includes(searchTerm.toLowerCase()) ||
        trackStr.includes(searchTerm) ||
        filenameStr.includes(searchTerm.toLowerCase());
      const conf = item.confidence || 0;
      const confMatch = conf >= minConfidence / 100;
      return searchMatch && confMatch;
    });
  }, [highConfData, searchTerm, minConfidence]);

  const handleExportCSV = () => {
    if (!filteredPlates || filteredPlates.length === 0) return;
    const headers = ['Track_ID', 'License_Plate', 'Confidence', 'Valid_Syntax', 'Frame_Number', 'Timestamp'];
    const rows = filteredPlates.map((p) => [
      p.track_id !== undefined ? p.track_id : p.Track_ID,
      `"${p.license_plate || p.License_Plate || ''}"`,
      p.confidence ? Number(p.confidence).toFixed(4) : (p.Confidence || '0.0000'),
      'TRUE',
      p.frame_number !== undefined ? p.frame_number : p.Frame_Number || '',
      `"${p.timestamp || p.Timestamp || ''}"`,
    ]);

    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map((e) => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `alpr_verified_plates_${currentRunId || 'export'}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '22px' }}>
      {/* Top Filter & Control Card */}
      <div className="card-panel" style={{ padding: '20px 24px', backgroundColor: '#ffffff' }}>
        <div style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '16px',
        }}>
          {/* Left: Search input & Confidence Slider */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flex: 1, minWidth: '280px', flexWrap: 'wrap' }}>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              background: '#f8fafc',
              border: '1px solid #cbd5e1',
              borderRadius: '999px',
              padding: '8px 16px',
              width: '100%',
              maxWidth: '340px',
            }}>
              <Search size={16} color="#94a3b8" />
              <input
                type="text"
                placeholder="Search plate, vehicle ID, filename..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                style={{
                  border: 'none',
                  background: 'transparent',
                  outline: 'none',
                  fontSize: '0.85rem',
                  color: '#0f172a',
                  width: '100%',
                }}
              />
            </div>

            {/* Confidence Slider Pill */}
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              background: '#f8fafc',
              border: '1px solid #e2e8f0',
              borderRadius: '999px',
              padding: '6px 14px',
              fontSize: '0.78rem',
              color: '#475569',
              fontWeight: 600,
            }}>
              <span>Min Conf: {minConfidence}%</span>
              <input
                type="range"
                min="0"
                max="95"
                step="5"
                value={minConfidence}
                onChange={(e) => setMinConfidence(Number(e.target.value))}
                style={{ cursor: 'pointer', width: '70px', accentColor: '#2563eb' }}
              />
            </div>
          </div>

          {/* Section View Selector Pill */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
            <div style={{
              display: 'flex',
              background: '#f1f5f9',
              borderRadius: '999px',
              padding: '3px',
              border: '1px solid #e2e8f0',
            }}>
              <button
                onClick={() => setActiveSection('all')}
                style={{
                  border: 'none',
                  background: activeSection === 'all' ? '#ffffff' : 'transparent',
                  color: activeSection === 'all' ? '#0f172a' : '#64748b',
                  borderRadius: '999px',
                  padding: '6px 14px',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  boxShadow: activeSection === 'all' ? '0 2px 6px rgba(0,0,0,0.06)' : 'none',
                }}
              >
                All Sections
              </button>
              <button
                onClick={() => setActiveSection('verified')}
                style={{
                  border: 'none',
                  background: activeSection === 'verified' ? '#ffffff' : 'transparent',
                  color: activeSection === 'verified' ? '#0f172a' : '#64748b',
                  borderRadius: '999px',
                  padding: '6px 14px',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  boxShadow: activeSection === 'verified' ? '0 2px 6px rgba(0,0,0,0.06)' : 'none',
                }}
              >
                Verified Plates ({filteredPlates.length})
              </button>
              <button
                onClick={() => setActiveSection('high_confidence')}
                style={{
                  border: 'none',
                  background: activeSection === 'high_confidence' ? '#ffffff' : 'transparent',
                  color: activeSection === 'high_confidence' ? '#0f172a' : '#64748b',
                  borderRadius: '999px',
                  padding: '6px 14px',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '6px',
                  boxShadow: activeSection === 'high_confidence' ? '0 2px 6px rgba(0,0,0,0.06)' : 'none',
                }}
              >
                <Sparkles size={13} color="#2563eb" />
                <span>High Confidence ({highConfData.total || 0})</span>
              </button>
            </div>

            {/* Table / Cards View Toggle (for verified plates) */}
            {(activeSection === 'all' || activeSection === 'verified') && (
              <div style={{
                display: 'flex',
                background: '#f1f5f9',
                borderRadius: '999px',
                padding: '3px',
                border: '1px solid #e2e8f0',
              }}>
                <button
                  onClick={() => setViewMode('table')}
                  title="Table view"
                  style={{
                    border: 'none',
                    background: viewMode === 'table' ? '#ffffff' : 'transparent',
                    color: viewMode === 'table' ? '#0f172a' : '#64748b',
                    borderRadius: '999px',
                    padding: '5px 10px',
                    fontSize: '0.78rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '4px',
                    boxShadow: viewMode === 'table' ? '0 2px 6px rgba(0,0,0,0.06)' : 'none',
                  }}
                >
                  <TableIcon size={13} /> Table
                </button>
                <button
                  onClick={() => setViewMode('cards')}
                  title="Card grid view"
                  style={{
                    border: 'none',
                    background: viewMode === 'cards' ? '#ffffff' : 'transparent',
                    color: viewMode === 'cards' ? '#0f172a' : '#64748b',
                    borderRadius: '999px',
                    padding: '5px 10px',
                    fontSize: '0.78rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '4px',
                    boxShadow: viewMode === 'cards' ? '0 2px 6px rgba(0,0,0,0.06)' : 'none',
                  }}
                >
                  <Layers size={13} /> Cards
                </button>
              </div>
            )}

            {/* Export CSV */}
            <button
              className="btn btn-secondary"
              onClick={handleExportCSV}
              disabled={filteredPlates.length === 0}
              style={{ padding: '8px 16px', fontSize: '0.82rem' }}
            >
              <DownloadCloud size={15} color="#2563eb" />
              <span>Export CSV</span>
            </button>
          </div>
        </div>
      </div>

      {/* SECTION 1: HIGH CONFIDENCE SECTION (Clean Responsive Card Grid) */}
      {(activeSection === 'all' || activeSection === 'high_confidence') && (
        <section className="card-panel" style={{ padding: '24px', backgroundColor: '#ffffff', border: '1px solid #bfdbfe' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '18px', flexWrap: 'wrap', gap: '10px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <div style={{
                width: '32px',
                height: '32px',
                borderRadius: '10px',
                background: '#eff6ff',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#2563eb',
              }}>
                <Sparkles size={18} />
              </div>
              <div>
                <h3 style={{ fontSize: '1.1rem', fontWeight: 800, color: '#0f172a', letterSpacing: '-0.02em' }}>
                  High Confidence Plate Crops
                </h3>
                <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '2px' }}>
                  Extracted crops from <code>plate_crops_high_confidence</code> ({filteredHighConf.length} images)
                </p>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span className="status-badge status-badge-emerald">
                HIGH CONFIDENCE DIRECTORY
              </span>
              {currentRunId && (
                <span className="status-badge status-badge-blue">
                  RUN: {currentRunId}
                </span>
              )}
            </div>
          </div>

          {loadingHighConf ? (
            <div style={{ padding: '40px', textAlign: 'center', color: '#64748b' }}>
              <div className="pulsing-dot" style={{ display: 'inline-block', marginRight: '8px' }} />
              <span>Loading high-confidence plate crops...</span>
            </div>
          ) : filteredHighConf.length === 0 ? (
            <div style={{ padding: '40px 20px', textAlign: 'center', background: '#f8fafc', borderRadius: '16px', border: '1px solid #e2e8f0' }}>
              <p style={{ fontSize: '0.9rem', fontWeight: 600, color: '#64748b' }}>
                No high-confidence plate crop images found for this run.
              </p>
              <p style={{ fontSize: '0.78rem', color: '#94a3b8', marginTop: '4px' }}>
                Plate crops meeting the confidence threshold are auto-routed to <code>plate_crops_high_confidence/</code>.
              </p>
            </div>
          ) : (
            /* Responsive Image-Card Grid */
            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))',
              gap: '18px',
            }}>
              {filteredHighConf.map((item, idx) => {
                const confPercent = Math.round((item.confidence || 0) * 100);
                const plateImgUrl = resolveApiUrl(item.plate_bilateral_url || item.plate_crop_url);
                const ctxImgUrl = resolveApiUrl(item.crop_url || item.context_image);

                return (
                  <div
                    key={`${item.track_id}-${item.frame_number}-${idx}`}
                    style={{
                      backgroundColor: '#ffffff',
                      border: '1px solid #e2e8f0',
                      borderRadius: '16px',
                      padding: '16px',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '12px',
                      boxShadow: '0 2px 8px rgba(0,0,0,0.03)',
                      transition: 'all 0.18s ease',
                    }}
                    onMouseEnter={(e) => {
                      e.currentTarget.style.borderColor = '#2563eb';
                      e.currentTarget.style.boxShadow = '0 8px 20px rgba(37, 99, 235, 0.08)';
                    }}
                    onMouseLeave={(e) => {
                      e.currentTarget.style.borderColor = '#e2e8f0';
                      e.currentTarget.style.boxShadow = '0 2px 8px rgba(0,0,0,0.03)';
                    }}
                  >
                    {/* Header: Track ID, Frame & Confidence */}
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <span className="status-badge status-badge-slate" style={{ fontSize: '0.74rem' }}>
                          <Hash size={11} /> TRACK #{item.track_id}
                        </span>
                        <span className="status-badge status-badge-slate" style={{ fontSize: '0.72rem', fontFamily: 'var(--font-mono)' }}>
                          FRAME {item.frame_number}
                        </span>
                      </div>

                      <span className="status-badge status-badge-emerald" style={{ fontSize: '0.74rem' }}>
                        {confPercent}% CONF
                      </span>
                    </div>

                    {/* Main Cropped Plate Image (Clickable for larger zoom inspection) */}
                    <div
                      onClick={() => {
                        if (plateImgUrl) {
                          setZoomImage({
                            url: plateImgUrl,
                            title: `Track #${item.track_id} — High-Confidence Plate Crop`,
                            filename: item.filename,
                            plateText: item.license_plate,
                            confidence: item.confidence,
                            frameNumber: item.frame_number,
                            contextUrl: ctxImgUrl,
                          });
                        }
                      }}
                      title="Click to view full-size crop"
                      style={{
                        width: '100%',
                        height: '110px',
                        borderRadius: '12px',
                        backgroundColor: '#f8fafc',
                        border: '1px solid #cbd5e1',
                        overflow: 'hidden',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        padding: '8px',
                        cursor: 'pointer',
                        position: 'relative',
                      }}
                    >
                      {plateImgUrl ? (
                        <img
                          src={plateImgUrl}
                          alt={item.filename || `Track ${item.track_id}`}
                          style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
                          onError={(e) => {
                            e.currentTarget.style.display = 'none';
                            e.currentTarget.nextSibling.style.display = 'block';
                          }}
                        />
                      ) : null}
                      <span style={{ fontSize: '0.78rem', color: '#94a3b8', display: plateImgUrl ? 'none' : 'block' }}>
                        Plate Crop Unavailable
                      </span>

                      <div style={{
                        position: 'absolute',
                        bottom: '6px',
                        right: '6px',
                        background: 'rgba(15, 23, 42, 0.75)',
                        color: '#ffffff',
                        borderRadius: '6px',
                        padding: '2px 6px',
                        fontSize: '0.65rem',
                        display: 'flex',
                        alignItems: 'center',
                        gap: '4px',
                      }}>
                        <Eye size={10} /> Zoom
                      </div>
                    </div>

                    {/* HSRP License Plate Render */}
                    <div style={{ display: 'flex', justifyContent: 'center' }}>
                      <div className="license-plate-badge" style={{ height: '32px' }}>
                        <div className="hsrp-strip" style={{ fontSize: '0.52rem', padding: '0 5px' }}>
                          <div className="chakra" style={{ width: '6px', height: '6px' }} />
                          <span>IND</span>
                        </div>
                        <div className="plate-text" style={{ fontSize: '0.92rem' }}>
                          {item.license_plate || 'PLATE DETECTED'}
                        </div>
                      </div>
                    </div>

                    {/* Filename & Dual Crop Trigger */}
                    <div style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      borderTop: '1px solid #f1f5f9',
                      paddingTop: '10px',
                      fontSize: '0.72rem',
                    }}>
                      <span
                        title={item.filename}
                        style={{
                          fontFamily: 'var(--font-mono)',
                          color: '#64748b',
                          maxWidth: '140px',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {item.filename || 'crop.png'}
                      </span>

                      <button
                        className="btn btn-secondary"
                        onClick={() => onSelectPlate && onSelectPlate(item)}
                        style={{ padding: '5px 10px', fontSize: '0.74rem' }}
                      >
                        <Eye size={12} color="#2563eb" /> Inspect Dual ROI
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* SECTION 2: VERIFIED PLATES TABLE & CARDS */}
      {(activeSection === 'all' || activeSection === 'verified') && (
        <section className="card-panel" style={{ padding: '24px', backgroundColor: '#ffffff' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '18px', flexWrap: 'wrap', gap: '10px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <ShieldCheck size={18} color="#059669" />
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a' }}>
                Verified Plates List ({filteredPlates.length})
              </h3>
            </div>
            {currentRunId && (
              <span className="status-badge status-badge-blue">
                RUN: {currentRunId}
              </span>
            )}
          </div>

          {filteredPlates.length === 0 ? (
            <div style={{ padding: '60px 20px', textAlign: 'center', color: '#94a3b8' }}>
              <p style={{ fontSize: '0.95rem', fontWeight: 600, color: '#64748b' }}>No verified plate records found</p>
              <p style={{ fontSize: '0.82rem', marginTop: '4px' }}>
                Run the pipeline on test footage or select an existing execution from Run History.
              </p>
            </div>
          ) : viewMode === 'table' ? (
            /* Table View */
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid #e2e8f0', color: '#64748b', fontSize: '0.78rem', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    <th style={{ padding: '12px 14px' }}>Vehicle / Crop</th>
                    <th style={{ padding: '12px 14px' }}>Track ID</th>
                    <th style={{ padding: '12px 14px' }}>Recognized License Plate</th>
                    <th style={{ padding: '12px 14px' }}>Confidence</th>
                    <th style={{ padding: '12px 14px' }}>Frame</th>
                    <th style={{ padding: '12px 14px' }}>Syntax</th>
                    <th style={{ padding: '12px 14px', textAlign: 'right' }}>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredPlates.map((p, idx) => {
                    const rawConf = p.confidence !== undefined ? p.confidence : parseFloat(p.Confidence || 0);
                    const confPercent = Math.round(rawConf * 100);
                    const isHighConf = rawConf >= 0.70;
                    const trackId = p.track_id !== undefined ? p.track_id : p.Track_ID;
                    const plateText = p.license_plate || p.License_Plate || 'UNKNOWN';
                    const frameNum = p.frame_number !== undefined ? p.frame_number : p.Frame_Number;

                    const thumbUrl = resolveApiUrl(
                      p.plate_bilateral_url || p.plate_crop_url || p.plate_bilateral || p.plate_crop || p.crop_url || p.context_image
                    );

                    return (
                      <tr
                        key={`${trackId}-${idx}`}
                        style={{
                          borderBottom: '1px solid #f1f5f9',
                          transition: 'background-color 0.15s ease',
                        }}
                        onMouseEnter={(e) => { e.currentTarget.style.backgroundColor = '#f8fafc'; }}
                        onMouseLeave={(e) => { e.currentTarget.style.backgroundColor = 'transparent'; }}
                      >
                        {/* Thumbnail */}
                        <td style={{ padding: '12px 14px' }}>
                          <div
                            onClick={() => onSelectPlate && onSelectPlate(p)}
                            style={{
                              width: '74px',
                              height: '42px',
                              borderRadius: '8px',
                              background: '#f8fafc',
                              overflow: 'hidden',
                              border: '1px solid #e2e8f0',
                              cursor: 'pointer',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              padding: '2px',
                            }}
                            title="Click to inspect dual crop"
                          >
                            {thumbUrl ? (
                              <img
                                src={thumbUrl}
                                alt={`Vehicle ${trackId}`}
                                style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
                                onError={(e) => {
                                  e.currentTarget.style.display = 'none';
                                  if (e.currentTarget.nextSibling) e.currentTarget.nextSibling.style.display = 'block';
                                }}
                              />
                            ) : null}
                            <span style={{ fontSize: '0.65rem', color: '#94a3b8', display: thumbUrl ? 'none' : 'block' }}>
                              ROI
                            </span>
                          </div>
                        </td>

                        {/* Track ID */}
                        <td style={{ padding: '12px 14px' }}>
                          <span className="status-badge status-badge-slate" style={{ fontFamily: 'var(--font-mono)' }}>
                            #{trackId}
                          </span>
                        </td>

                        {/* Plate Badge */}
                        <td style={{ padding: '12px 14px' }}>
                          <div className="license-plate-badge" style={{ height: '34px' }}>
                            <div className="hsrp-strip" style={{ fontSize: '0.5rem', padding: '0 5px' }}>
                              <div className="chakra" style={{ width: '6px', height: '6px' }} />
                              <span>IND</span>
                            </div>
                            <div className="plate-text" style={{ fontSize: '0.95rem' }}>
                              {plateText}
                            </div>
                          </div>
                        </td>

                        {/* Confidence */}
                        <td style={{ padding: '12px 14px' }}>
                          <span className={`status-badge ${isHighConf ? 'status-badge-emerald' : 'status-badge-amber'}`}>
                            {confPercent}%
                          </span>
                        </td>

                        {/* Frame */}
                        <td style={{ padding: '12px 14px', fontFamily: 'var(--font-mono)', fontSize: '0.8rem', color: '#64748b' }}>
                          {frameNum !== undefined ? frameNum : '--'}
                        </td>

                        {/* Syntax */}
                        <td style={{ padding: '12px 14px' }}>
                          <span className="status-badge status-badge-emerald">
                            VALID RTO
                          </span>
                        </td>

                        {/* Action */}
                        <td style={{ padding: '12px 14px', textAlign: 'right' }}>
                          <button
                            className="btn btn-secondary"
                            onClick={() => onSelectPlate && onSelectPlate(p)}
                            style={{ padding: '6px 12px', fontSize: '0.78rem' }}
                          >
                            <Eye size={13} color="#2563eb" /> Inspect Dual ROI
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            /* Cards View */
            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))',
              gap: '16px',
            }}>
              {filteredPlates.map((p, idx) => {
                const rawConf = p.confidence !== undefined ? p.confidence : parseFloat(p.Confidence || 0);
                const confPercent = Math.round(rawConf * 100);
                const isHighConf = rawConf >= 0.70;
                const trackId = p.track_id !== undefined ? p.track_id : p.Track_ID;
                const plateText = p.license_plate || p.License_Plate || 'UNKNOWN';

                const ctxUrl = resolveApiUrl(p.crop_url || p.context_image);
                const plateCropUrl = resolveApiUrl(p.plate_bilateral_url || p.plate_crop_url || p.plate_bilateral || p.plate_crop);

                return (
                  <div
                    key={`${trackId}-${idx}`}
                    style={{
                      backgroundColor: '#ffffff',
                      border: '1px solid #e2e8f0',
                      borderRadius: '16px',
                      padding: '16px',
                      boxShadow: '0 2px 8px rgba(0,0,0,0.03)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '12px',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span className="status-badge status-badge-slate">TRACK #{trackId}</span>
                      <span className={`status-badge ${isHighConf ? 'status-badge-emerald' : 'status-badge-amber'}`}>
                        {confPercent}% CONF
                      </span>
                    </div>

                    {/* Dual thumbnail preview (Context ROI + Plate Crop) */}
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px' }}>
                      {/* Context Crop */}
                      <div style={{
                        height: '90px',
                        borderRadius: '10px',
                        backgroundColor: '#f8fafc',
                        border: '1px solid #e2e8f0',
                        overflow: 'hidden',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                      }}>
                        {ctxUrl ? (
                          <img
                            src={ctxUrl}
                            alt="Vehicle Context"
                            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                            onError={(e) => { e.currentTarget.style.display = 'none'; }}
                          />
                        ) : (
                          <span style={{ fontSize: '0.7rem', color: '#94a3b8' }}>Context ROI</span>
                        )}
                      </div>

                      {/* Plate Crop */}
                      <div style={{
                        height: '90px',
                        borderRadius: '10px',
                        backgroundColor: '#f8fafc',
                        border: '1px solid #e2e8f0',
                        overflow: 'hidden',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        padding: '6px',
                      }}>
                        {plateCropUrl ? (
                          <img
                            src={plateCropUrl}
                            alt="Plate Crop"
                            style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
                            onError={(e) => { e.currentTarget.style.display = 'none'; }}
                          />
                        ) : (
                          <span style={{ fontSize: '0.7rem', color: '#94a3b8' }}>Plate Crop</span>
                        )}
                      </div>
                    </div>

                    {/* License Plate */}
                    <div style={{ display: 'flex', justifyContent: 'center' }}>
                      <div className="license-plate-badge">
                        <div className="hsrp-strip">
                          <div className="chakra" />
                          <span>IND</span>
                        </div>
                        <div className="plate-text">{plateText}</div>
                      </div>
                    </div>

                    <button
                      className="btn btn-secondary"
                      onClick={() => onSelectPlate && onSelectPlate(p)}
                      style={{ width: '100%', padding: '8px', fontSize: '0.82rem' }}
                    >
                      <Eye size={14} color="#2563eb" /> Inspect Dual-Crop ROI
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Zoom Inspector Modal for High-Confidence Crops */}
      {zoomImage && (
        <div className="modal-overlay" onClick={() => setZoomImage(null)}>
          <div
            className="modal-content"
            onClick={(e) => e.stopPropagation()}
            style={{ maxWidth: '720px', width: '90%', padding: '24px', backgroundColor: '#ffffff', borderRadius: '20px' }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
              <div>
                <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#0f172a' }}>{zoomImage.title}</h3>
                <span style={{ fontSize: '0.75rem', fontFamily: 'var(--font-mono)', color: '#64748b' }}>
                  {zoomImage.filename}
                </span>
              </div>
              <button
                className="btn btn-secondary"
                onClick={() => setZoomImage(null)}
                style={{ padding: '6px 12px', fontSize: '0.8rem' }}
              >
                Close
              </button>
            </div>

            <div style={{
              background: '#f8fafc',
              border: '1px solid #cbd5e1',
              borderRadius: '16px',
              padding: '20px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              marginBottom: '18px',
              minHeight: '220px',
            }}>
              <img
                src={zoomImage.url}
                alt={zoomImage.title}
                style={{ maxWidth: '100%', maxHeight: '380px', objectFit: 'contain', borderRadius: '8px' }}
              />
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span className="status-badge status-badge-emerald">
                  {Math.round((zoomImage.confidence || 0) * 100)}% CONFIDENCE
                </span>
                <span className="status-badge status-badge-slate">
                  FRAME {zoomImage.frameNumber}
                </span>
              </div>

              <div className="license-plate-badge">
                <div className="hsrp-strip">
                  <div className="chakra" />
                  <span>IND</span>
                </div>
                <div className="plate-text">{zoomImage.plateText || 'UNKNOWN'}</div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
