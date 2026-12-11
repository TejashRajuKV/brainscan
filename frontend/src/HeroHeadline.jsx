import React, { useEffect, useRef, useState } from 'react';

const palette = { x: '#182634', b: '#5b98bd', p: '#e2b79a' };
const icons = [
  ['.......xx', '.....xxbx', '...xxbbx.', '.xxbbbx..', 'xxbxxb...', '..xbx....', '...x.....', '.........', '.........'],
  ['..xxxxx..', '.xbxbxbx.', 'xbxxbxxbx', 'xbbxbxbbx', 'xbxxbxxbx', 'xbxbxbxbx', '.xbxbxbx.', '..xxxxx..', '.........'],
  ['.........', '..xxxxx..', '.xbbbbbx.', '.xb...bx.', '.xb.x.bx.', '.xb...bx.', '.xbbbbbx.', '..xxxxx..', '.........'],
  ['.........', '...xxx...', '...xbx...', '.xxx.xxx.', '.xb...bx.', '.xxx.xxx.', '...xbx...', '...xxx...', '.........'],
  ['.x.....x.', '.x....bb.', '.x.ppbb..', '.x...b...', '.x..b..p.', '.xbb..pp.', '.xb......', '.xxxxxxx.', '.........'],
  ['..p...p..', '...x.x...', '.p..x..p.', '..xxbxx..', '.x.bb..x.', '..xxbxx..', '.p..x..p.', '...x.x...', '..p...p..'],
  ['.........', '.x.x.x.x.', '.xxxxxxx.', 'xxbbbbxxx', '.xbxbxbx.', 'xxbbbbxxx', '.xxxxxxx.', '.x.x.x.x.', '.........'],
];

function letters(text, offset = 0) {
  return [...text].map((char, index) => (
    <span key={index} className="headline-letter" style={{ '--letter-delay': `${1470 + (offset + index) * 146}ms` }}>
      {char === ' ' ? '\u00a0' : char}
    </span>
  ));
}

export default function HeroHeadline() {
  const heading = useRef(null);
  const [replay, setReplay] = useState(0);

  useEffect(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let visible = false;
    let timer;

    function syncReplay() {
      clearInterval(timer);
      if (visible && !document.hidden && !motion.matches) {
        timer = window.setInterval(() => setReplay((current) => current + 1), 9000);
      }
    }

    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.intersectionRatio >= .55;
      syncReplay();
    }, { threshold: .55 });
    observer.observe(heading.current);
    motion.addEventListener('change', syncReplay);
    document.addEventListener('visibilitychange', syncReplay);
    return () => {
      observer.disconnect();
      motion.removeEventListener('change', syncReplay);
      document.removeEventListener('visibilitychange', syncReplay);
      clearInterval(timer);
    };
  }, []);

  return (
    <h1 id="hero-title" ref={heading} aria-label="See beyond the score.">
      <span key={`icons-${replay}`} className="headline-icons" aria-hidden="true">
        {icons.map((pixels, index) => (
          <span key={index} className={`headline-icon${index === 0 ? ' headline-plane' : ''}`}
            style={{ '--icon-delay': `${640 + index * 96}ms`, '--ink-delay': `${1410 + index * 431}ms` }}
          >
            <svg viewBox="0 0 9 9" shapeRendering="crispEdges" focusable="false">
              {Object.entries(palette).map(([pixel, color]) => (
                <path key={pixel} fill={color} d={pixels.flatMap((row, y) => [...row].map((value, x) => (
                  value === pixel ? `M${x} ${y}h1v1h-1z` : ''
                ))).join('')} />
              ))}
            </svg>
          </span>
        ))}
      </span>
      <span key={`letters-${replay}`} aria-hidden="true">{letters('See beyond')}<em>{letters('the score.', 10)}</em></span>
    </h1>
  );
}
