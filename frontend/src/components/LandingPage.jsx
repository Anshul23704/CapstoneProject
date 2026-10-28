import React from 'react';
import { ClipLoader } from 'react-spinners';
import { ArrowRight } from './Icons';

export default function LandingPage({ onLaunch, isTransitioning }) {
  return (
    <div style={{
      minHeight: '100svh',
      width: '100%',
      backgroundColor: '#f0f4f9',
      display: 'flex',
      flexDirection: 'column',
      justifyContent: 'space-between',
      position: 'relative',
      overflowX: 'hidden',
      boxSizing: 'border-box',
    }}>
      {/* Minimal Top Header (Inspired by ChronoTask) */}
      <header style={{
        padding: '24px 48px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        maxWidth: '1280px',
        width: '100%',
        margin: '0 auto',
        boxSizing: 'border-box',
      }}>
        {/* Clean Logo Mark (ChronoTask Style) */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div style={{
            width: '38px',
            height: '38px',
            borderRadius: '12px',
            backgroundColor: '#ffffff',
            boxShadow: '0 4px 14px rgba(15, 23, 42, 0.08)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            border: '1px solid #e2e8f0',
          }}>
            <div style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: '3.5px',
              padding: '6px',
            }}>
              <span style={{ width: '7px', height: '7px', borderRadius: '50%', backgroundColor: '#2563eb' }} />
              <span style={{ width: '7px', height: '7px', borderRadius: '50%', backgroundColor: '#0f172a' }} />
              <span style={{ width: '7px', height: '7px', borderRadius: '50%', backgroundColor: '#0f172a' }} />
              <span style={{ width: '7px', height: '7px', borderRadius: '50%', backgroundColor: '#0f172a' }} />
            </div>
          </div>

          <div style={{ fontSize: '1.05rem', fontWeight: 800, color: '#0f172a', letterSpacing: '-0.02em' }}>
            VisionCore
          </div>
        </div>

        {/* Minimal Nav Center */}
        <nav style={{
          display: 'flex',
          alignItems: 'center',
          gap: '32px',
          fontSize: '0.88rem',
          fontWeight: 600,
          color: '#475569',
        }}>
          <span style={{ cursor: 'pointer', transition: 'color 0.15s' }}>Pipeline Console</span>
          <span style={{ cursor: 'pointer', transition: 'color 0.15s' }}>Verified Plates</span>
          <span style={{ cursor: 'pointer', transition: 'color 0.15s' }}>Run History</span>
        </nav>

        {/* Right Action */}
        <div>
          <button
            className="btn btn-primary"
            onClick={onLaunch}
            disabled={isTransitioning}
            style={{
              padding: '9px 22px',
              fontSize: '0.85rem',
              fontWeight: 700,
              borderRadius: '999px',
            }}
          >
            {isTransitioning ? (
              <ClipLoader size={14} color="#ffffff" />
            ) : (
              'Get Started'
            )}
          </button>
        </div>
      </header>

      {/* Main Hero (ChronoTask Center Focus) */}
      <main style={{
        flex: 1,
        maxWidth: '980px',
        width: '100%',
        margin: '0 auto',
        padding: '60px 24px 60px',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        textAlign: 'center',
        boxSizing: 'border-box',
      }}>
        {/* Floating 3D Rounded Icon Mark (Directly from ChronoTask Image) */}
        <div style={{
          width: '76px',
          height: '76px',
          borderRadius: '24px',
          backgroundColor: '#ffffff',
          boxShadow: '0 20px 40px -10px rgba(37, 99, 235, 0.2), 0 4px 12px rgba(15, 23, 42, 0.06)',
          border: '1px solid #e2e8f0',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          marginBottom: '32px',
          transform: 'translateY(0)',
          transition: 'transform 0.3s ease',
        }}>
          <div style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: '7px',
          }}>
            <span style={{ width: '13px', height: '13px', borderRadius: '50%', backgroundColor: '#2563eb', boxShadow: '0 0 10px rgba(37, 99, 235, 0.4)' }} />
            <span style={{ width: '13px', height: '13px', borderRadius: '50%', backgroundColor: '#0f172a' }} />
            <span style={{ width: '13px', height: '13px', borderRadius: '50%', backgroundColor: '#0f172a' }} />
            <span style={{ width: '13px', height: '13px', borderRadius: '50%', backgroundColor: '#0f172a' }} />
          </div>
        </div>

        {/* Official Project Title (Clean, Large, Bold) */}
        <h1 style={{
          fontSize: 'clamp(2.3rem, 4.8vw, 3.8rem)',
          fontWeight: 800,
          letterSpacing: '-0.035em',
          lineHeight: '1.14',
          color: '#0f172a',
          maxWidth: '920px',
          marginBottom: '20px',
        }}>
          Gleaning of Automotive Entity Details from Dynamically Occluded Environments
        </h1>

        {/* Official Project Subtitle */}
        <h2 style={{
          fontSize: 'clamp(1.15rem, 2.2vw, 1.45rem)',
          fontWeight: 500,
          color: '#2563eb',
          letterSpacing: '-0.015em',
          maxWidth: '780px',
          lineHeight: '1.4',
          marginBottom: '18px',
        }}>
          Multi-Frame Intelligence for Robust Vehicle Recognition
        </h2>

        {/* Short One-Line Introduction */}
        <p style={{
          fontSize: '1rem',
          color: '#64748b',
          lineHeight: '1.6',
          maxWidth: '680px',
          marginBottom: '38px',
        }}>
          Multi-frame neural tracking and transformer-based OCR for robust vehicle recognition under dynamic occlusion.
        </p>

        {/* Prominent "Get Started" CTA Button */}
        <div>
          <button
            className="btn btn-primary"
            onClick={onLaunch}
            disabled={isTransitioning}
            style={{
              padding: '16px 44px',
              fontSize: '1.05rem',
              fontWeight: 700,
              gap: '12px',
              borderRadius: '999px',
              boxShadow: '0 10px 28px rgba(37, 99, 235, 0.35)',
              minWidth: '220px',
            }}
          >
            {isTransitioning ? (
              <>
                <ClipLoader size={18} color="#ffffff" />
                <span>Entering Dashboard...</span>
              </>
            ) : (
              <>
                <span>Get Started</span>
                <ArrowRight size={18} />
              </>
            )}
          </button>
        </div>
      </main>

      {/* Minimal Footer */}
      <footer style={{
        padding: '24px 48px',
        maxWidth: '1280px',
        width: '100%',
        margin: '0 auto',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        fontSize: '0.82rem',
        color: '#94a3b8',
        boxSizing: 'border-box',
      }}>
        <span>ALPR Vision Core • Autonomous Vehicle Recognition</span>
      </footer>
    </div>
  );
}
