/**
 * api.js — Centralized API configuration and URL resolution for ALPR UI.
 * Dynamically resolves API origin so localhost, 127.0.0.1, and LAN IP all work seamlessly without CORS issues.
 */

export const getApiBase = () => {
  if (typeof window !== 'undefined') {
    const host = window.location.hostname || '127.0.0.1';
    // If backend port is specified in environment or defaults to 8000
    const port = process.env.REACT_APP_API_PORT || '8000';
    return `${window.location.protocol}//${host}:${port}`;
  }
  return 'http://127.0.0.1:8000';
};

export const API_BASE = getApiBase();

/**
 * Resolves any relative URL (e.g. /outputs/...) into a fully qualified browser URL.
 */
export const resolveApiUrl = (path) => {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) {
    // If already absolute but pointed to a different localhost/127.0.0.1 host, normalize it
    try {
      const u = new URL(path);
      if (typeof window !== 'undefined' && (u.hostname === 'localhost' || u.hostname === '127.0.0.1')) {
        return `${window.location.protocol}//${window.location.hostname || '127.0.0.1'}:${u.port || '8000'}${u.pathname}${u.search}`;
      }
    } catch (e) {
      // ignore
    }
    return path;
  }
  const base = getApiBase();
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${base}${cleanPath}`;
};
