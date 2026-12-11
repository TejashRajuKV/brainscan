import React, { useEffect, useId, useRef, useState } from 'react';
import { Activity, ArrowDown, ArrowUpRight, Pause, Play, RotateCcw } from 'lucide-react';
import { createBrainSketch, sketchRegions } from './brainSketch.js';
import './brainSketch.css';

export default function BrainSketch() {
  const svg = useRef(null);
  const controller = useRef(null);
  const instance = useId();
  const outlineId = `${instance}-brain-outline`;
  const pencilId = `${instance}-pencil-grain`;
  const hatchId = `${instance}-paper-hatching`;
  const [selected, setSelected] = useState('frontal');
  const [hovered, setHovered] = useState(null);
  const [visible, setVisible] = useState(false);
  const [started, setStarted] = useState(false);
  const [paused, setPaused] = useState(false);
  const [finished, setFinished] = useState(false);
  const [signals, setSignals] = useState(true);
  const [reduced, setReduced] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [tabActive, setTabActive] = useState(() => !document.hidden);
  const active = sketchRegions.find(({ id }) => id === (hovered ?? selected));

  useEffect(() => {
    const drawing = svg.current;
    const player = createBrainSketch(drawing, instance, () => setFinished(true));
    controller.current = player;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.intersectionRatio >= .3), { threshold: .3 });
    observer.observe(drawing);

    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    const updateMotion = () => setReduced(preference.matches);
    const updateTab = () => setTabActive(!document.hidden);
    preference.addEventListener('change', updateMotion);
    document.addEventListener('visibilitychange', updateTab);
    return () => {
      preference.removeEventListener('change', updateMotion);
      document.removeEventListener('visibilitychange', updateTab);
      observer.disconnect();
      player.dispose();
      controller.current = null;
    };
  }, []);

  useEffect(() => {
    if (!started && visible && tabActive && !reduced) {
      controller.current?.restart();
      setStarted(true);
    }
    controller.current?.setPlaying(started && visible && tabActive && !paused && !finished && !reduced);
  }, [started, visible, tabActive, paused, finished, reduced]);

  useEffect(() => {
    for (const part of svg.current.querySelectorAll('[data-sketch-region], [data-region-label]')) {
      part.toggleAttribute('data-region-active', (part.dataset.sketchRegion ?? part.dataset.regionLabel) === active.id);
    }
  }, [active.id]);

  function replay() {
    controller.current?.restart();
    setStarted(true);
    setPaused(false);
    setFinished(false);
  }

  function selectRegion(id) {
    setHovered(null);
    setSelected(id);
  }

  return (
    <section id="brain-anatomy" className="brain-sketch light-section" aria-labelledby="brain-sketch-title">
      <div className="shell brain-sketch-layout">
        <header className="brain-sketch-intro">
          <h2 id="brain-sketch-title">Meet the brain</h2>
          <p>Watch the brain take shape, then select a region to see what it does.</p>
        </header>
        <figure className="sketch-figure">
          <div className="sketch-viewbar">
            <span>Side view</span>
            <button type="button" className="sketch-switch" aria-pressed={signals} onClick={() => setSignals(!signals)}>
              <Activity size={15} aria-hidden="true" /> Neural signals
            </button>
          </div>
          <div className="sketch-art">
            <svg ref={svg} className="sketch-diagram" viewBox="0 0 900 496" role="img"
              aria-label="Hand-drawn side view of the brain, with coloured lobes, cerebellum and brainstem"
              data-active-region={active?.id}
              data-show-signals={signals}
              onPointerOver={(event) => {
                if (event.pointerType === 'mouse') setHovered(event.target.closest('[data-sketch-region]')?.dataset.sketchRegion ?? null);
              }}
              onPointerLeave={() => setHovered(null)}
              onClick={(event) => {
                const id = event.target.closest('[data-sketch-region]')?.dataset.sketchRegion;
                if (id) selectRegion(id);
              }}
            >
              <defs>
                <filter id={pencilId} x="-5%" y="-5%" width="110%" height="110%">
                  <feTurbulence type="fractalNoise" baseFrequency=".022" numOctaves="2" seed="3" data-sketch-layer="grain" />
                  <feDisplacementMap in="SourceGraphic" scale="2.6" />
                </filter>
                <clipPath id={outlineId}><path data-sketch-layer="outline" /></clipPath>
                <pattern id={hatchId} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
                  <path d="M 0 0 V 6" stroke="#424d58" strokeWidth=".7" opacity=".22" />
                </pattern>
                {sketchRegions.map(({ id, color, shade }) => (
                  <linearGradient key={id} id={`${instance}-${id}-wash`} x1="12%" y1="0%" x2="78%" y2="100%">
                    <stop stopColor="#fffaf1" offset="0" />
                    <stop stopColor={color} offset=".33" />
                    <stop stopColor={shade} offset="1" />
                  </linearGradient>
                ))}
              </defs>
              <g filter={`url(#${pencilId})`} data-sketch-layer="base" />
              <g clipPath={`url(#${outlineId})`} data-sketch-layer="washes" />
              <rect className="sketch-fade sketch-hatching" style={{ '--draw-delay': '5.5s' }}
                width="900" height="496" fill={`url(#${hatchId})`} clipPath={`url(#${outlineId})`} />
              <g filter={`url(#${pencilId})`} data-sketch-layer="lines" />
              <g className="sketch-fade" style={{ '--draw-delay': '8.4s' }} data-sketch-layer="network" />
              <g data-sketch-layer="pulses" />
              <g data-sketch-layer="labels" />
            </svg>
          </div>
          <figcaption className="sketch-toolbar">
            <span>Illustrative brain anatomy</span>
            {!reduced && (
              <div className="sketch-playback" role="group" aria-label="Drawing playback">
                <button type="button" disabled={!started || finished} onClick={() => setPaused(!paused)}>
                  {paused ? <Play size={15} aria-hidden="true" /> : <Pause size={15} aria-hidden="true" />}
                  {paused ? 'Resume' : 'Pause'}
                </button>
                <button type="button" onClick={replay}><RotateCcw size={15} aria-hidden="true" /> Draw it again</button>
              </div>
            )}
          </figcaption>
        </figure>
        <div className="brain-sketch-copy">
          <div className="sketch-regions" role="group" aria-label="Brain regions">
            {sketchRegions.map(({ id, name, color }) => (
              <button key={id} type="button" aria-pressed={selected === id} onClick={() => selectRegion(id)}>
                <span style={{ background: color }} aria-hidden="true" />
                {name}
                <ArrowUpRight className="sketch-region-arrow" size={12} aria-hidden="true" />
              </button>
            ))}
          </div>
          <div className="sketch-info" aria-live="polite" aria-atomic="true" style={{ '--region-color': active.color }}>
            <h3>{active.name}</h3>
            <p>{active.detail}</p>
          </div>
          <a className="chapter-link" href="#brain-model">Explore the 3D brain <ArrowDown size={16} aria-hidden="true" /></a>
        </div>
      </div>
    </section>
  );
}
