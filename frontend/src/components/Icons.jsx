import React from 'react';

// Common SVG Wrapper
const SvgIcon = ({ size = 18, color = 'currentColor', className = '', style = {}, children, viewBox = '0 0 24 24', fill = 'none', stroke = 'currentColor', strokeWidth = 2 }) => (
  <svg
    width={size}
    height={size}
    viewBox={viewBox}
    fill={fill}
    stroke={stroke === 'currentColor' ? color : stroke}
    strokeWidth={strokeWidth}
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    style={{ display: 'inline-block', verticalAlign: 'middle', flexShrink: 0, ...style }}
  >
    {children}
  </svg>
);

export const Play = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} fill={color} stroke="none" {...props}>
    <polygon points="5 3 19 12 5 21 5 3"></polygon>
  </SvgIcon>
);
export const PlayIcon = Play;

export const StopCircle = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <circle cx="12" cy="12" r="10"></circle>
    <rect x="9" y="9" width="6" height="6"></rect>
  </SvgIcon>
);
export const StopIcon = StopCircle;

export const UploadCloud = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <polyline points="16 16 12 12 8 16"></polyline>
    <line x1="12" y1="12" x2="12" y2="21"></line>
    <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"></path>
    <polyline points="16 16 12 12 8 16"></polyline>
  </SvgIcon>
);
export const UploadIcon = UploadCloud;

export const Video = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <polygon points="23 7 16 12 23 17 23 7"></polygon>
    <rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>
  </SvgIcon>
);
export const VideoIcon = Video;

export const Film = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"></rect>
    <line x1="7" y1="2" x2="7" y2="22"></line>
    <line x1="17" y1="2" x2="17" y2="22"></line>
    <line x1="2" y1="12" x2="22" y2="12"></line>
    <line x1="2" y1="7" x2="7" y2="7"></line>
    <line x1="2" y1="17" x2="7" y2="17"></line>
    <line x1="17" y1="17" x2="22" y2="17"></line>
    <line x1="17" y1="7" x2="22" y2="7"></line>
  </SvgIcon>
);
export const FilmIcon = Film;

export const Cpu = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect>
    <rect x="9" y="9" width="6" height="6"></rect>
    <line x1="9" y1="1" x2="9" y2="4"></line>
    <line x1="15" y1="1" x2="15" y2="4"></line>
    <line x1="9" y1="20" x2="9" y2="23"></line>
    <line x1="15" y1="20" x2="15" y2="23"></line>
    <line x1="20" y1="9" x2="23" y2="9"></line>
    <line x1="20" y1="14" x2="23" y2="14"></line>
    <line x1="1" y1="9" x2="4" y2="9"></line>
    <line x1="1" y1="14" x2="4" y2="14"></line>
  </SvgIcon>
);
export const CpuIcon = Cpu;

export const CheckCircle = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
    <polyline points="22 4 12 14.01 9 11.01"></polyline>
  </SvgIcon>
);
export const CheckIcon = CheckCircle;

export const AlertTriangle = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"></path>
    <line x1="12" y1="9" x2="12" y2="13"></line>
    <line x1="12" y1="17" x2="12.01" y2="17"></line>
  </SvgIcon>
);

export const ShieldCheck = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
    <path d="m9 12 2 2 4-4"></path>
  </SvgIcon>
);

export const Activity = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
  </SvgIcon>
);

export const Zap = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
  </SvgIcon>
);

export const Clock = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <circle cx="12" cy="12" r="10"></circle>
    <polyline points="12 6 12 12 16 14"></polyline>
  </SvgIcon>
);

export const Eye = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
    <circle cx="12" cy="12" r="3"></circle>
  </SvgIcon>
);
export const EyeIcon = Eye;

export const Hash = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <line x1="4" y1="9" x2="20" y2="9"></line>
    <line x1="4" y1="15" x2="20" y2="15"></line>
    <line x1="10" y1="3" x2="8" y2="21"></line>
    <line x1="16" y1="3" x2="14" y2="21"></line>
  </SvgIcon>
);

export const Table = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
    <line x1="3" y1="9" x2="21" y2="9"></line>
    <line x1="3" y1="15" x2="21" y2="15"></line>
    <line x1="12" y1="3" x2="12" y2="21"></line>
  </SvgIcon>
);

export const History = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"></path>
    <path d="M3 3v5h5"></path>
    <polyline points="12 7 12 12 15 15"></polyline>
  </SvgIcon>
);
export const HistoryIcon = History;

export const DownloadCloud = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <polyline points="8 17 12 21 16 17"></polyline>
    <line x1="12" y1="12" x2="12" y2="21"></line>
    <path d="M20.88 18.09A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.29"></path>
  </SvgIcon>
);
export const DownloadIcon = DownloadCloud;

export const FileText = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
    <polyline points="14 2 14 8 20 8"></polyline>
    <line x1="16" y1="13" x2="8" y2="13"></line>
    <line x1="16" y1="17" x2="8" y2="17"></line>
    <polyline points="10 9 9 9 8 9"></polyline>
  </SvgIcon>
);

export const Search = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <circle cx="11" cy="11" r="8"></circle>
    <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
  </SvgIcon>
);
export const SearchIcon = Search;

export const Filter = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"></polygon>
  </SvgIcon>
);

export const X = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <line x1="18" y1="6" x2="6" y2="18"></line>
    <line x1="6" y1="6" x2="18" y2="18"></line>
  </SvgIcon>
);
export const CloseIcon = X;

export const ArrowRight = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <line x1="5" y1="12" x2="19" y2="12"></line>
    <polyline points="12 5 19 12 12 19"></polyline>
  </SvgIcon>
);

export const Layers = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>
    <polyline points="2 17 12 22 22 17"></polyline>
    <polyline points="2 12 12 17 22 12"></polyline>
  </SvgIcon>
);

export const Sliders = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <line x1="4" y1="21" x2="4" y2="14"></line>
    <line x1="4" y1="10" x2="4" y2="3"></line>
    <line x1="12" y1="21" x2="12" y2="12"></line>
    <line x1="12" y1="8" x2="12" y2="3"></line>
    <line x1="20" y1="21" x2="20" y2="16"></line>
    <line x1="20" y1="12" x2="20" y2="3"></line>
    <line x1="1" y1="14" x2="7" y2="14"></line>
    <line x1="9" y1="8" x2="15" y2="8"></line>
    <line x1="17" y1="16" x2="23" y2="16"></line>
  </SvgIcon>
);

export const EyeOff = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"></path>
    <line x1="1" y1="1" x2="23" y2="23"></line>
  </SvgIcon>
);

export const Sparkles = ({ size = 18, color = 'currentColor', ...props }) => (
  <SvgIcon size={size} color={color} {...props}>
    <path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"></path>
    <path d="M5 3v4"></path>
    <path d="M19 17v4"></path>
    <path d="M3 5h4"></path>
    <path d="M17 19h4"></path>
  </SvgIcon>
);


