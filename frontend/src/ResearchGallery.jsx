import React, { useEffect, useRef } from 'react';
import { ArrowLeft, ArrowRight } from 'lucide-react';
import DecodeText from './DecodeText.jsx';
import scan from './assets/gallery-model-focus.webp';
import film from './assets/gallery-scan-audit.webp';
import suite from './assets/gallery-mri-suite.webp';
import stack from './assets/gallery-slice-stack.webp';

const illustrations = [
  { title: 'MRI suite', image: suite, alt: 'Ivory MRI scanner and patient bed with pale lavender accents' },
  { title: 'Scan audit', image: film, alt: 'Two similar axial MRI scans side by side on translucent sheets' },
  { title: 'Slice stack', image: stack, alt: 'Separate axial MRI planes suspended above one another' },
  { title: 'Model focus', image: scan, alt: 'Axial MRI illustration with a region highlighted in colour' },
];
const marqueeTerms = ['MRI classification', 'Duplicate audit', 'Patient-level splits', 'Model comparison', 'Explainability'];

export default function ResearchGallery() {
  const trackRef = useRef(null);
  const drag = useRef(null);

  useEffect(() => {
    const track = trackRef.current;

    function positionCards() {
      const bounds = track.getBoundingClientRect();
      const center = bounds.left + bounds.width / 2;
      const segment = track.firstElementChild.offsetWidth;
      for (const card of track.children) {
        const rect = card.getBoundingClientRect();
        const distance = (rect.left + rect.width / 2 - center) / segment;
        card.style.setProperty('--gallery-distance', Math.max(-1.5, Math.min(1.5, distance)));
      }
    }

    const resize = new ResizeObserver(positionCards);
    resize.observe(track);
    track.addEventListener('scroll', positionCards, { passive: true });
    positionCards();
    return () => {
      resize.disconnect();
      track.removeEventListener('scroll', positionCards);
    };
  }, []);

  function step(direction) {
    const track = trackRef.current;
    const [first, second] = track.children;
    const distance = second.offsetLeft - first.offsetLeft;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    track.scrollBy({ left: distance * direction, behavior: reduced ? 'instant' : 'smooth' });
  }

  function finishDrag(event) {
    if (drag.current?.pointerId !== event.pointerId) return;
    drag.current = null;
    event.currentTarget.removeAttribute('data-dragging');
  }

  return (
    <section id="gallery" className="research-gallery" aria-labelledby="gallery-title">
      <div className="gallery-heading shell" data-reveal>
        <h2 id="gallery-title"><DecodeText text="From scan to explanation." /></h2>
        <div className="gallery-controls">
          <button type="button" onClick={() => step(-1)} aria-label="Previous illustration"><ArrowLeft size={20} aria-hidden="true" /></button>
          <button type="button" onClick={() => step(1)} aria-label="Next illustration"><ArrowRight size={20} aria-hidden="true" /></button>
        </div>
      </div>
      <div className="research-marquee" data-marquee aria-hidden="true">
        <div className="marquee-belt">
          {[0, 1].map((copy) => (
            <div className="marquee-copy" key={copy}>
              {marqueeTerms.map((term) => <span key={term}>{term}</span>)}
            </div>
          ))}
        </div>
      </div>
      <div className="gallery-track" ref={trackRef} role="region" aria-label="Illustration gallery" tabIndex={0}
        onPointerDown={(event) => {
          if (event.pointerType !== 'mouse' || event.button !== 0 || !event.target.closest('.gallery-card')) return;
          drag.current = { pointerId: event.pointerId, x: event.clientX, scrollLeft: event.currentTarget.scrollLeft };
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          const start = drag.current;
          if (start?.pointerId !== event.pointerId) return;
          const distance = event.clientX - start.x;
          const track = event.currentTarget;
          if (Math.abs(distance) < 6 && !track.hasAttribute('data-dragging')) return;
          track.setAttribute('data-dragging', '');
          track.scrollLeft = start.scrollLeft - distance;
        }}
        onPointerUp={finishDrag}
        onPointerCancel={finishDrag}
        onLostPointerCapture={finishDrag}
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
          event.preventDefault();
          step(event.key === 'ArrowRight' ? 1 : -1);
        }}
      >
        {illustrations.map(({ title, image, alt }) => (
          <figure className="gallery-card" key={title}>
            <div className="gallery-card-art"><img src={image} alt={alt} loading="lazy" draggable={false} data-anime-image="gallery" /></div>
            <figcaption>{title} <span>Illustration</span></figcaption>
          </figure>
        ))}
      </div>
    </section>
  );
}
