import React, { useId, useState } from 'react';

export default function HeroBrain() {
  const fill = useId();
  const [winking, setWinking] = useState(false);

  return (
    <button type="button" className="hero-brain" aria-label="Make the brain wink" aria-pressed={winking}
      onClick={() => setWinking((previous) => !previous)}>
      <svg viewBox="0 0 250 206" focusable="false" aria-hidden="true">
        <defs>
          <radialGradient id={fill} cx="32%" cy="18%" r="84%">
            <stop stopColor="#fff8ff" />
            <stop offset=".45" stopColor="#e9d9f2" />
            <stop offset=".81" stopColor="#cdb9df" />
            <stop offset="1" stopColor="#a58dbb" />
          </radialGradient>
          <linearGradient id={`${fill}-edge`} x1="15%" y1="5%" x2="85%" y2="100%">
            <stop stopColor="#fff7fb" />
            <stop offset=".5" stopColor="#82718e" />
            <stop offset="1" stopColor="#594763" />
          </linearGradient>
          <pattern id={`${fill}-hatch`} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(33)">
            <path d="M0 0v5 M2 3v2" stroke="#554661" strokeWidth=".65" opacity=".19" />
          </pattern>
          <filter id={`${fill}-pencil`} x="-5%" y="-8%" width="110%" height="116%">
            <feTurbulence type="fractalNoise" baseFrequency=".067" numOctaves="3" seed="14" />
            <feDisplacementMap in="SourceGraphic" scale="2.4" />
          </filter>
          <path id={`${fill}-outline`} d="M126 34c-6-11-19-17-33-14-11 2-21 9-25 19-17-1-32 10-36 26-15 5-24 17-24 31 0 10 4 17 10 24-3 17 8 32 24 37 11 17 35 21 57 13 9 9 23 11 32 3 13 8 29 5 37-5 20 3 38-7 43-24 18-6 29-23 24-40 3-16-4-30-18-37-2-18-17-31-34-31-7-14-21-22-36-20-9 1-16 7-21 18Z" />
        </defs>
        <ellipse className="hero-brain-shadow" cx="126" cy="190" rx="72" ry="8" />
        <g className="hero-brain-body">
          <g filter={`url(#${fill}-pencil)`}>
            <use href={`#${fill}-outline`} fill={`url(#${fill})`} stroke={`url(#${fill}-edge)`} strokeWidth="3.2" strokeLinejoin="round" />
            <use href={`#${fill}-outline`} fill={`url(#${fill}-hatch)`} />
            <path d="M20 89c2-9 8-15 18-18 5-15 15-23 33-23 5-15 23-24 37-20m20 12c3-9 12-16 24-16 12 0 22 8 27 19"
              fill="none" stroke="#fff8fb" strokeWidth="3.5" strokeLinecap="round" opacity=".82" />
            <path d="M126 34c4 9 1 18-5 24m-53-19c-4 10 2 19 12 22 8 2 16-2 19-8M32 65c8-1 16 1 21 8 5 6 5 14 2 20m-37 27c9-5 21-4 28 3m-4 34c4-9 14-13 25-11m116-110c0 11-7 19-18 21-5 1-12 0-17-4m69 14c-9-2-20 3-24 12m42 25c-8-6-20-6-28 0m4 40c-7-5-15-6-22-3m-90 29c-3-6-3-11 1-16m68 14c1-5-2-10-5-13"
              fill="none" stroke="#665374" strokeWidth="2.3" strokeLinecap="round" />
            <path d="M63 77c4-5 12-6 19-3m87 1c6-4 14-3 19 2M26 129l12-7m-9 14 15-9m-11 15 8-5m153 19 12-10m-20 15 10-9M101 28l-9-4m11 9-8-4"
              stroke="#604e71" strokeWidth="1.7" strokeLinecap="round" fill="none" />
          </g>
          <g className="hero-brain-eyes">
            <ellipse cx="88" cy="103" rx="13" ry="16" fill="#fffaf4" />
            <ellipse className="hero-brain-open-eye" cx="160" cy="103" rx="13" ry="16" fill="#fffaf4" />
            <g className="hero-brain-pupils" fill="#302e29">
              <ellipse cx="88" cy="105" rx="6.8" ry="9.3" />
              <circle cx="90" cy="101" r="1.7" fill="#fff" />
              <g className="hero-brain-open-eye">
                <ellipse cx="160" cy="105" rx="6.8" ry="9.3" />
                <circle cx="162" cy="101" r="1.7" fill="#fff" />
              </g>
            </g>
          </g>
          <path className="hero-brain-wink" d="M147 106q13-14 26 0" fill="none" stroke="#302e29" strokeWidth="4" strokeLinecap="round" />
          <path d="M55 124l5-6m0 7 5-6m117 5 5-6m0 7 5-6" stroke="#80776b" fill="none" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M112 121q12 13 24 0c-3 22-19 22-24 0Z" fill="#454137" stroke="#454137" strokeWidth="1.8" strokeLinejoin="round" />
          <path d="M118 135q6-5 12 0-6 5-12 0Z" fill="#b9afa0" />
        </g>
        <g className="hero-brain-sparkles" fill="#696156">
          <path d="M227 12q2 8 9 9-7 1-9 9-1-8-8-9 7-1 8-9ZM14 26q1 5 6 6-5 1-6 6-1-5-6-6 5-1 6-6Z" />
          <circle cx="235" cy="40" r="2.5" />
        </g>
      </svg>
    </button>
  );
}
