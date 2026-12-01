"use client";

import { useId } from "react";

export function BrandMark({ className = "h-9 w-9" }: { className?: string }) {
  const id = useId().replace(/:/g, "");
  const tile = `${id}-tile`;
  const rim = `${id}-rim`;
  const iris = `${id}-iris`;

  return (
    <svg viewBox="0 0 40 40" className={className} aria-hidden="true">
      <defs>
        <radialGradient id={tile} cx="32%" cy="18%" r="85%">
          <stop offset="0%" stopColor="#12304a" />
          <stop offset="58%" stopColor="#071525" />
          <stop offset="100%" stopColor="#040b14" />
        </radialGradient>
        <linearGradient id={rim} x1="6" y1="4" x2="34" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#e0faff" />
          <stop offset="38%" stopColor="#22d3ee" />
          <stop offset="100%" stopColor="#34d399" />
        </linearGradient>
        <radialGradient id={iris} cx="38%" cy="32%" r="70%">
          <stop offset="0%" stopColor="#ecfeff" />
          <stop offset="28%" stopColor="#22d3ee" />
          <stop offset="72%" stopColor="#0e7490" />
          <stop offset="100%" stopColor="#047857" />
        </radialGradient>
      </defs>
      <rect x="0.8" y="0.8" width="38.4" height="38.4" rx="11" fill={`url(#${tile})`} stroke={`url(#${rim})`} strokeWidth="1.2" />
      <circle cx="15.6" cy="15.4" r="8.35" fill="#041019" stroke={`url(#${rim})`} strokeWidth="1.7" />
      <path
        d="M11.1 11.6a5.2 5.2 0 0 1 4.8-1.7"
        fill="none"
        stroke="#f0fdff"
        strokeOpacity="0.7"
        strokeWidth="0.9"
        strokeLinecap="round"
      />
      <path d="M10.2 15.5Q15.6 11.35 21 15.5Q15.6 19.65 10.2 15.5Z" fill="#d5f4fb" />
      <path d="M10.2 15.5Q15.6 11.35 21 15.5" fill="none" stroke="#083344" strokeWidth="1.15" strokeLinecap="round" />
      <circle cx="15.6" cy="15.55" r="3.05" fill={`url(#${iris})`} />
      <circle cx="15.6" cy="15.55" r="1.35" fill="#020617" />
      <circle cx="14.45" cy="14.55" r="0.62" fill="#f8feff" />
      <path d="M22.5 22.2 31.5 31.2" stroke={`url(#${rim})`} strokeWidth="2.55" strokeLinecap="round" />
    </svg>
  );
}
