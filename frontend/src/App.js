import React, { useState, useEffect, useRef } from 'react';
import LandingPage from './components/LandingPage';
import Sidebar from './components/Sidebar';
import DashboardHeader from './components/DashboardHeader';
import VideoControlPanel from './components/VideoControlPanel';
import StageTelemetry from './components/StageTelemetry';
import LivePlateTicker from './components/LivePlateTicker';
import ResultsGallery from './components/ResultsGallery';
import DualCropInspectorModal from './components/DualCropInspectorModal';
import VideoPlayerModal from './components/VideoPlayerModal';
import HistoricalRunsModal from './components/HistoricalRunsModal';
import { ShieldCheck, AlertTriangle, CheckCircle, Eye, EyeOff } from './components/Icons';
import { API_BASE } from './api';

export default function App() {
  const [view, setView] = useState('landing'); // 'landing' | 'app'
  const [isTransitioning, setIsTransitioning] = useState(false);
  const [activeTab, setActiveTab] = useState('dashboard'); // 'dashboard' | 'results'
  const [showLiveFeed, setShowLiveFeed] = useState(true); // Enabled so user sees incremental detections!
  const [serverStatus, setServerStatus] = useState(null);
  const [videos, setVideos] = useState([]);
  const [selectedVideo, setSelectedVideo] = useState('');
  const [isRunning, setIsRunning] = useState(false);
  const [isStopping, setIsStopping] = useState(false);
  const [pipelineStatus, setPipelineStatus] = useState('idle'); // 'idle' | 'running' | 'stopped' | 'completed' | 'error'
  const [currentRunId, setCurrentRunId] = useState('');
  const [telemetry, setTelemetry] = useState(null);
  const [livePlates, setLivePlates] = useState([]);
  const [runResults, setRunResults] = useState(null);
  const [pastRuns, setPastRuns] = useState([]);

  // Modals state
  const [selectedPlateForModal, setSelectedPlateForModal] = useState(null);
  const [activeVideoModal, setActiveVideoModal] = useState(null); // { runId, videoUrl }
  const [historyModalOpen, setHistoryModalOpen] = useState(false);
  const [toast, setToast] = useState(null);

  const eventSourceRef = useRef(null);

  const showToast = (type, message) => {
    setToast({ type, message });
    setTimeout(() => {
      setToast(null);
    }, 4500);
  };

  const handleLaunchApp = () => {
    setIsTransitioning(true);
    // Smooth, brief transition without artificial delay
    setTimeout(() => {
      setView('app');
      setIsTransitioning(false);
    }, 350);
  };

  const handleNavigateHome = () => {
    setView('landing');
  };

  // 1. Initial Data Fetching
  const fetchStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/status`);
      if (res.ok) {
        const data = await res.json();
        setServerStatus(data);
        if (!data.is_running && isRunning) {
          setIsRunning(false);
          setPipelineStatus((prev) => (prev === 'running' ? 'completed' : prev));
        } else if (data.is_running && !isRunning) {
          setIsRunning(true);
          setPipelineStatus('running');
        }
        if (data.current_run_id && !currentRunId) {
          setCurrentRunId(data.current_run_id);
        }
        if (data.latest_telemetry && Object.keys(data.latest_telemetry).length > 0 && !telemetry) {
          setTelemetry(data.latest_telemetry);
        }
      }
    } catch (err) {
      setServerStatus({ status: 'offline', error: err.message });
    }
  };

  const fetchVideos = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/videos`);
      if (res.ok) {
        const data = await res.json();
        const vids = data.videos || [];
        setVideos(vids);
        if (vids.length > 0 && !selectedVideo) {
          setSelectedVideo(vids[0].path);
        }
      }
    } catch (err) {
      console.error('Failed to fetch videos:', err);
    }
  };

  const fetchRuns = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/runs`);
      if (res.ok) {
        const data = await res.json();
        const runs = data.runs || [];
        setPastRuns(runs);
        if (runs.length > 0 && !currentRunId) {
          loadRunResults(runs[0].run_id);
        }
      }
    } catch (err) {
      console.error('Failed to fetch runs:', err);
    }
  };

  const loadRunResults = async (runId) => {
    try {
      const res = await fetch(`${API_BASE}/api/runs/${runId}/results`);
      if (res.ok) {
        const data = await res.json();
        setRunResults(data);
        setCurrentRunId(runId);
      }
    } catch (err) {
      console.error(`Failed to load results for ${runId}:`, err);
    }
  };

  useEffect(() => {
    fetchStatus();
    fetchVideos();
    fetchRuns();

    const interval = setInterval(() => {
      fetchStatus();
    }, 4000);

    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 2. Setup Server-Sent Events (SSE) Stream
  useEffect(() => {
    let es;
    try {
      es = new EventSource(`${API_BASE}/api/pipeline/stream`);
      eventSourceRef.current = es;

      es.onmessage = (event) => {
        if (!event.data) return;
        try {
          const parsed = JSON.parse(event.data);
          const { type, data } = parsed;

          if (type === 'telemetry') {
            setTelemetry(data);
            if (data.run_id) setCurrentRunId(data.run_id);
            setIsRunning(true);
            setPipelineStatus('running');
          } else if (type === 'new_plate' && data) {
            const incomingId = data.track_id !== undefined ? data.track_id : data.Track_ID;
            setLivePlates((prev) => {
              const filtered = prev.filter((p) => {
                const existingId = p.track_id !== undefined ? p.track_id : p.Track_ID;
                return existingId !== incomingId;
              });
              return [data, ...filtered];
            });
          } else if (type === 'complete') {
            setIsRunning(false);
            setPipelineStatus((prev) => (prev === 'stopped' ? 'stopped' : 'completed'));
            showToast('success', `Pipeline completed for run ${data?.run_id || ''}!`);
            fetchRuns();
            if (data?.run_id) {
              loadRunResults(data.run_id);
            }
          } else if (type === 'stopped') {
            setIsRunning(false);
            setPipelineStatus('stopped');
            showToast('info', 'Pipeline execution stopped.');
            fetchRuns();
          } else if (type === 'error') {
            setIsRunning(false);
            setPipelineStatus('error');
            showToast('error', `Pipeline execution error: ${data?.message || 'Unknown error'}`);
          }
        } catch (e) {
          // heartbeat or unparseable
        }
      };

      es.onerror = () => {
        // SSE automatically reconnects
      };
    } catch (e) {
      console.error('SSE initialization error:', e);
    }

    return () => {
      if (es) es.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Incremental live plates polling sync while running (guarantees feed is fresh)
  useEffect(() => {
    if (!isRunning) return;
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/pipeline/live-plates`);
        if (res.ok) {
          const data = await res.json();
          if (Array.isArray(data.plates) && data.plates.length > 0) {
            setLivePlates(data.plates);
          }
        }
      } catch (err) {
        // ignore background poll error
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [isRunning]);

  // 3. Pipeline Control Actions
  const handleStartPipeline = async () => {
    if (!selectedVideo || isRunning) return;
    try {
      const res = await fetch(`${API_BASE}/api/pipeline/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_source: selectedVideo }),
      });
      const data = await res.json();
      if (res.ok) {
        setIsRunning(true);
        setPipelineStatus('running');
        setTelemetry({ frame_idx: 0, total_frames: 0, fps: 0, active_count: 0, finalized_count: 0, fused_success: 0, no_plate: 0 });
        setLivePlates([]); // Clear previous run results so live feed only shows current run!
        setShowLiveFeed(true); // Auto-open live feed
        setActiveTab('dashboard');
        showToast('info', 'Pipeline execution started. Streaming telemetry and live detections...');
      } else {
        showToast('error', data.detail || data.error || 'Failed to start pipeline');
      }
    } catch (err) {
      showToast('error', `Start error: ${err.message}`);
    }
  };

  const handleStopPipeline = async () => {
    if (isStopping) return;
    setIsStopping(true);
    try {
      showToast('info', 'Dispatching stop cancellation to pipeline...');
      const res = await fetch(`${API_BASE}/api/pipeline/stop`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      });
      if (res.ok) {
        setIsRunning(false);
        setPipelineStatus('stopped');
        showToast('info', 'Pipeline execution halted.');
        fetchRuns();
      } else {
        // Fallback GET
        const resGet = await fetch(`${API_BASE}/api/pipeline/stop`);
        if (resGet.ok) {
          setIsRunning(false);
          setPipelineStatus('stopped');
          showToast('info', 'Pipeline execution halted.');
          fetchRuns();
        } else {
          showToast('error', `Failed to stop: HTTP ${res.status}`);
        }
      }
    } catch (err) {
      console.warn('POST stop failed, attempting GET fallback:', err);
      try {
        const resGet = await fetch(`${API_BASE}/api/pipeline/stop`);
        if (resGet.ok) {
          setIsRunning(false);
          setPipelineStatus('stopped');
          showToast('info', 'Pipeline execution halted.');
          fetchRuns();
          return;
        }
      } catch (err2) {}
      showToast('error', `Stop error: ${err.message}`);
    } finally {
      setIsStopping(false);
    }
  };

  const handleVideoUploaded = (newPath) => {
    fetchVideos();
    setSelectedVideo(newPath);
    showToast('success', 'Footage uploaded and selected as primary input.');
  };

  const handleSelectRun = (runId) => {
    loadRunResults(runId);
    setActiveTab('results');
    showToast('info', `Loaded verified outputs for run: ${runId}`);
  };

  const handleOpenVideoPlayer = (runId, videoUrl) => {
    const rId = runId || currentRunId;
    const vUrl = videoUrl || (runResults?.has_video ? runResults.video_url : null);
    if (vUrl) {
      setActiveVideoModal({ runId: rId, videoUrl: vUrl });
    } else {
      showToast('info', 'Annotated MP4 video not present for this run.');
    }
  };

  // 4. View Switching: Landing Page (ChronoTask Style)
  if (view === 'landing') {
    return (
      <div style={{ minHeight: '100vh', background: '#f0f4f9' }}>
        {/* Toast Notification Banner */}
        {toast && (
          <div style={{
            position: 'fixed',
            top: '24px',
            right: '28px',
            zIndex: 2000,
            background: toast.type === 'error' ? '#881337' : (toast.type === 'success' ? '#064e3b' : '#0f172a'),
            border: `1px solid ${toast.type === 'error' ? '#f43f5e' : (toast.type === 'success' ? '#10b981' : '#38bdf8')}`,
            borderRadius: '12px',
            padding: '12px 20px',
            boxShadow: '0 10px 25px rgba(0,0,0,0.2)',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            color: '#fff',
            fontSize: '0.88rem',
            fontWeight: 600,
            animation: 'fadeIn 0.2s ease-out',
          }}>
            {toast.type === 'error' ? <AlertTriangle size={18} color="#f43f5e" /> : <CheckCircle size={18} color="#10b981" />}
            <span>{toast.message}</span>
          </div>
        )}

        <LandingPage
          onLaunch={handleLaunchApp}
          isTransitioning={isTransitioning}
        />
      </div>
    );
  }

  // 5. Main Dashboard View (Image 3 Style: Framed Light UI with Dark Sidebar)
  return (
    <div style={{
      minHeight: '100vh',
      backgroundColor: '#f0f4f9',
      display: 'flex',
      alignItems: 'stretch',
      padding: '18px 24px',
      boxSizing: 'border-box',
    }}>
      {/* Toast Notification Banner */}
      {toast && (
        <div style={{
          position: 'fixed',
          top: '28px',
          right: '32px',
          zIndex: 2000,
          background: toast.type === 'error' ? '#881337' : (toast.type === 'success' ? '#064e3b' : '#0f172a'),
          border: `1px solid ${toast.type === 'error' ? '#f43f5e' : (toast.type === 'success' ? '#10b981' : '#38bdf8')}`,
          borderRadius: '12px',
          padding: '12px 20px',
          boxShadow: '0 10px 25px rgba(0,0,0,0.15)',
          display: 'flex',
          alignItems: 'center',
          gap: '10px',
          color: '#fff',
          fontSize: '0.88rem',
          fontWeight: 600,
          animation: 'fadeIn 0.2s ease-out',
        }}>
          {toast.type === 'error' ? <AlertTriangle size={18} color="#f43f5e" /> : <CheckCircle size={18} color="#10b981" />}
          <span>{toast.message}</span>
        </div>
      )}

      {/* Outer Dashboard Frame (Image 3 Style: Dark Sidebar + Soft Light Main Canvas) */}
      <div style={{
        display: 'flex',
        width: '100%',
        maxWidth: '1680px',
        margin: '0 auto',
        borderRadius: '28px',
        boxShadow: '0 10px 40px rgba(15, 23, 42, 0.08)',
        overflow: 'hidden',
        background: '#ffffff',
      }}>
        {/* Left Dark Sidebar */}
        <Sidebar
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          onOpenHistory={() => setHistoryModalOpen(true)}
          onNavigateHome={handleNavigateHome}
          serverStatus={serverStatus}
          isRunning={isRunning}
        />

        {/* Main Content Area (Soft Off-White Light Canvas) */}
        <div style={{
          flex: 1,
          backgroundColor: '#f0f4f9',
          display: 'flex',
          flexDirection: 'column',
          padding: '32px 36px',
          overflowY: 'auto',
          maxHeight: 'calc(100vh - 36px)',
        }}>
          {/* Top Dashboard Header (Search, Footage Pill, Action Button) */}
          <DashboardHeader
            activeTab={activeTab}
            setActiveTab={setActiveTab}
            videos={videos}
            selectedVideo={selectedVideo}
            setSelectedVideo={setSelectedVideo}
            isRunning={isRunning}
            isStopping={isStopping}
            onStartPipeline={handleStartPipeline}
            onStopPipeline={handleStopPipeline}
            currentRunId={currentRunId}
            hasOutputVideo={runResults?.has_video}
            onOpenVideoPlayer={() => handleOpenVideoPlayer()}
          />

          {/* Main Views */}
          <main style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '20px' }}>
            {activeTab === 'dashboard' && (
              <>
                {/* Section 1: Video Input & Execution Controls */}
                <VideoControlPanel
                  videos={videos}
                  selectedVideo={selectedVideo}
                  setSelectedVideo={setSelectedVideo}
                  isRunning={isRunning}
                  isStopping={isStopping}
                  onStartPipeline={handleStartPipeline}
                  onStopPipeline={handleStopPipeline}
                  onVideoUploaded={handleVideoUploaded}
                  currentRunId={currentRunId}
                  hasOutputVideo={runResults?.has_video}
                  onOpenVideoPlayer={() => handleOpenVideoPlayer()}
                />

                {/* Section 2: 10-Stage Pipeline Telemetry Flow */}
                <StageTelemetry telemetry={telemetry} isRunning={isRunning} pipelineStatus={pipelineStatus} />

                {/* Section 3: Show Live Recognition Toggle Strip */}
                <div
                  className="card-panel"
                  style={{
                    padding: '16px 24px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: '14px',
                    backgroundColor: '#ffffff',
                  }}
                >
                  <div
                    className="switch-container"
                    onClick={() => setShowLiveFeed((prev) => !prev)}
                    title="Toggle real-time recognized license plates display"
                  >
                    <div className={`switch-track ${showLiveFeed ? 'active' : ''}`}>
                      <div className="switch-thumb" />
                    </div>
                    <div>
                      <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#0f172a' }}>
                        Show Live Recognition
                      </span>
                      <span style={{ fontSize: '0.78rem', color: '#64748b', marginLeft: '12px' }}>
                        {showLiveFeed
                          ? 'Real-time vehicle detection cards visible (click to inspect ROI)'
                          : 'Live feed cards hidden • Stream and background OCR active'}
                      </span>
                    </div>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <span className={`status-badge ${showLiveFeed ? 'status-badge-blue' : 'status-badge-slate'}`}>
                      {showLiveFeed ? <Eye size={12} /> : <EyeOff size={12} />}
                      <span>{showLiveFeed ? 'VISIBLE' : 'HIDDEN'}</span>
                    </span>
                    {livePlates.length > 0 && (
                      <span className="status-badge status-badge-emerald">
                        {livePlates.length} PLATES CAPTURED
                      </span>
                    )}
                  </div>
                </div>

                {/* Live Recognition Feed: Only rendered when toggled ON */}
                {showLiveFeed && (
                  <LivePlateTicker
                    plates={livePlates}
                    isRunning={isRunning}
                    pipelineStatus={pipelineStatus}
                    onSelectPlate={(plate) => setSelectedPlateForModal(plate)}
                  />
                )}
              </>
            )}

            {activeTab === 'results' && (
              <ResultsGallery
                runResults={runResults}
                currentRunId={currentRunId}
                onSelectPlate={(plate) => setSelectedPlateForModal(plate)}
                onOpenVideoPlayer={() => handleOpenVideoPlayer()}
              />
            )}
          </main>

          {/* Minimal Clean Footer */}
          <footer style={{
            marginTop: '32px',
            paddingTop: '20px',
            borderTop: '1px solid #e2e8f0',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '12px',
            fontSize: '0.78rem',
            color: '#64748b',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <ShieldCheck size={16} color="#2563eb" />
              <span>Vision Core ALPR • Capstone Neural OCR Architecture</span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '18px', fontFamily: 'var(--font-mono)' }}>
              <span>YOLOv11 Multi-Class</span>
              <span>BoT-SORT Re-ID</span>
              <span>TrOCR Transformer</span>
              <span>Indian RTO Syntactic Filter</span>
            </div>
          </footer>
        </div>
      </div>

      {/* Modals */}
      {selectedPlateForModal && (
        <DualCropInspectorModal
          plate={selectedPlateForModal}
          onClose={() => setSelectedPlateForModal(null)}
        />
      )}

      {activeVideoModal && (
        <VideoPlayerModal
          runId={activeVideoModal.runId}
          videoUrl={activeVideoModal.videoUrl}
          onClose={() => setActiveVideoModal(null)}
        />
      )}

      {historyModalOpen && (
        <HistoricalRunsModal
          runs={pastRuns}
          currentRunId={currentRunId}
          onSelectRun={handleSelectRun}
          onClose={() => setHistoryModalOpen(false)}
          onPlayVideo={(runId, url) => {
            setHistoryModalOpen(false);
            handleOpenVideoPlayer(runId, url);
          }}
        />
      )}
    </div>
  );
}
