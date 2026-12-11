import React, { useId } from 'react';

export default function TinyRobot() {
  const id = useId();

  return (
    <svg className="tiny-robot" viewBox="29 11 107 145" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id={`${id}-ivory`} x1="12%" y1="5%" x2="86%" y2="100%">
          <stop stopColor="#fffaf0" />
          <stop offset=".53" stopColor="#f5ead8" />
          <stop offset="1" stopColor="#d8c8b8" />
        </linearGradient>
        <linearGradient id={`${id}-lavender`} x1="17%" y1="0%" x2="82%" y2="100%">
          <stop stopColor="#c9b9e0" />
          <stop offset="1" stopColor="#9784b6" />
        </linearGradient>
        <linearGradient id={`${id}-visor`} x1="10%" y1="10%" x2="85%" y2="100%">
          <stop stopColor="#384459" />
          <stop offset="1" stopColor="#222a3a" />
        </linearGradient>
        <radialGradient id={`${id}-eye`}>
          <stop stopColor="#e4ffff" />
          <stop offset=".65" stopColor="#abecf4" />
          <stop offset="1" stopColor="#6bc6dc" />
        </radialGradient>
      </defs>

      <g stroke="#4d4755" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round">
        <g>
          <path d="M88 107h12l1 28H90Z" fill="#3d3946" />
          <path d="M90 139q2-5 8-5h9q8 0 9 9v4H88v-5Z" fill={`url(#${id}-lavender)`} />
          <path d="M89 146h26" stroke="#fff4e6" opacity=".65" />
        </g>
        <g>
          <path d="M63 107h12l-1 29H62Z" fill="#4d4552" />
          <path d="M61 139q2-5 8-5h9q8 0 9 9v5H58v-5Z" fill={`url(#${id}-ivory)`} />
          <path d="M59 147h27" stroke="#a493b9" strokeWidth="3" />
        </g>
        <g>
          <path d="M104 92q8 0 11 7l3 10q-2 6-7 4l-7-13Z" fill={`url(#${id}-lavender)`} />
          <rect x="55" y="85" width="51" height="34" rx="13" fill={`url(#${id}-ivory)`} />
          <rect x="73" y="96" width="23" height="13" rx="5" fill={`url(#${id}-lavender)`} />
          <path d="M80 102h9" stroke="#e2f8fb" strokeWidth="2.4" />
          <g className="tiny-robot-arm">
            <path d="M53 92q-7 0-9 7l-1 11q2 6 8 4l6-14Z" fill={`url(#${id}-ivory)`} />
            <path d="m44 108 8 2-2 4q-5 2-7-4Z" fill={`url(#${id}-lavender)`} />
          </g>

          <path d="M77 83h15v8H77Z" fill="#4d4552" />
          <path d="m76 38-4-15" fill="none" stroke="#625871" strokeWidth="3" />
          <circle cx="71" cy="20" r="4.6" fill={`url(#${id}-eye)`} />
          <path d="M42 47q3-11 15-13l48-1q17 2 22 14l1 22q-3 16-18 18L58 88q-14-2-18-15Z" fill={`url(#${id}-lavender)`} />
          <path d="M48 46q4-10 16-12l44 1q15 1 18 13l2 18q-1 15-17 18l-50 1q-13-2-16-14Z" fill={`url(#${id}-ivory)`} />
          <ellipse cx="44" cy="61" rx="7" ry="10" fill={`url(#${id}-lavender)`} />
          <ellipse cx="43" cy="61" rx="2.1" ry="4.1" fill="#b9e7ee" stroke="none" />
          <rect x="55" y="43" width="65" height="34" rx="14" fill={`url(#${id}-visor)`} />
          <path d="M61 51q6-5 17-4" fill="none" stroke="#f5f2f8" opacity=".34" />
          <g stroke="none">
            <ellipse cx="74" cy="57.5" rx="6.5" ry="8" fill={`url(#${id}-eye)`} />
            <ellipse cx="102" cy="57.5" rx="6.5" ry="8" fill={`url(#${id}-eye)`} />
            <circle cx="72.5" cy="55" r="2" fill="#fff" opacity=".9" />
            <circle cx="100.5" cy="55" r="2" fill="#fff" opacity=".9" />
            <ellipse cx="66" cy="67" rx="4.5" ry="2.25" fill="#d5a7cc" />
            <ellipse cx="110" cy="67" rx="4.5" ry="2.25" fill="#d5a7cc" />
          </g>
          <path d="M82.5 65.5q5.5 3.5 11 0c-.8 6.7-10.2 6.7-11 0Z" fill="#bcecf3" stroke="none" />
        </g>
      </g>
    </svg>
  );
}
