import React, { useEffect, useId, useRef, useState } from 'react';
import { ArrowDown, ArrowLeft, ArrowUpRight, Move, Pause, Play, RotateCcw, ScanLine } from 'lucide-react';
import { SiteFooter, SiteHeader } from './SiteChrome.jsx';
import { createBrainScene } from './brainScene.js';
import fallbackArt from './assets/mri-slice-stack-light.webp';
import './brain.css';

const regions = [
  {
    title: 'Glioma', location: 'Within brain tissue', color: '#397a67', position: [.84, .24, -.64],
    description: 'Gliomas develop in glial cells, which support nerve cells. They can form in different parts of the brain and spinal cord.',
    source: 'https://www.cancer.gov/publications/dictionaries/cancer-terms/def/glial-tumor',
  },
  {
    title: 'Meningioma', location: 'Membranes around the brain', color: '#6650a2', position: [-.58, 1.11, -.61],
    description: 'Meningiomas develop in the membranes that cover the brain and spinal cord. The marker illustrates a surface location.',
    source: 'https://www.cancer.gov/rare-brain-spine-tumor/tumors/meningioma',
  },
  {
    title: 'Pituitary tumour', location: 'Gland at the base of the brain', color: '#a25834', position: [0, -.79, -.54],
    description: 'Pituitary tumours form in the pituitary gland, a small hormone-producing gland at the base of the brain.',
    source: 'https://www.cancer.gov/types/pituitary/what-are-pituitary-tumors',
  },
];

export function BrainExperience({ embedded = false }) {
  const captionId = useId();
  const guideId = useId();
  const GuideHeading = embedded ? 'h3' : 'h2';
  const DetailHeading = embedded ? 'h4' : 'h3';
  const host = useRef(null);
  const labels = useRef(null);
  const scene = useRef(null);
  const layout = useRef(null);
  const [selected, setSelected] = useState(0);
  const [separated, setSeparated] = useState(false);
  const [rotating, setRotating] = useState(false);
  const [reduced, setReduced] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [available, setAvailable] = useState(true);
  const [ready, setReady] = useState(false);
  const active = regions[selected];

  useEffect(() => {
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (event) => setReduced(event.matches);
    preference.addEventListener('change', onChange);
    return () => preference.removeEventListener('change', onChange);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    createBrainScene(host.current, labels.current, regions, controller.signal).then((viewer) => {
      if (controller.signal.aborted) {
        viewer?.dispose();
        return;
      }
      scene.current = viewer;
      setReady(true);
    }, () => {
      if (!controller.signal.aborted) setAvailable(false);
    });
    return () => {
      controller.abort();
      scene.current?.dispose();
      scene.current = null;
    };
  }, []);

  useEffect(() => {
    scene.current?.update({ selected, separated, rotating, reduced });
  }, [ready, selected, separated, rotating, reduced]);

  useEffect(() => {
    if (!embedded || !ready || reduced) {
      scene.current?.setProgress(0);
      layout.current.style.removeProperty('--brain-progress');
      return;
    }

    const panel = layout.current;
    const sheet = panel.closest('.brain-inline-sheet');
    const section = sheet.parentElement;
    let lastChapter = -1;
    let frame = 0;

    function trackScroll() {
      frame = 0;
      const bounds = section.getBoundingClientRect();
      const stickyTop = parseFloat(getComputedStyle(sheet).top);
      const distance = section.offsetHeight - window.innerHeight;
      const travel = distance > 0 && Number.isFinite(stickyTop)
        ? (stickyTop - bounds.top) / distance
        : -bounds.top / (window.innerHeight * .57);
      const progress = Math.max(0, Math.min(1, travel));
      const chapter = Math.min(regions.length - 1, Math.floor(progress * regions.length));
      panel.style.setProperty('--brain-progress', progress);
      scene.current?.setProgress(progress);
      if (chapter !== lastChapter) {
        lastChapter = chapter;
        setSelected(chapter);
      }
    }

    function schedule() {
      if (!frame) frame = requestAnimationFrame(trackScroll);
    }

    const resize = new ResizeObserver(schedule);
    resize.observe(section);
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    schedule();
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', schedule);
    };
  }, [embedded, ready, reduced]);

  return (
    <div ref={layout} className={embedded ? 'brain-layout brain-page brain-inline-panel' : 'brain-layout'}>
      <figure className="brain-figure">
        <div className="brain-stage" tabIndex={ready ? 0 : undefined} role="group"
          aria-label="Interactive brain diagram" aria-describedby={captionId}
          onKeyDown={(event) => {
            if (event.target !== event.currentTarget || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
            event.preventDefault();
            scene.current?.rotate(event.key === 'ArrowLeft' ? -.2 : .2);
          }}
        >
          <div className="brain-canvas" ref={host} />
          <div className="brain-labels" ref={labels} hidden={!ready}>
            {regions.map(({ title, color }, index) => (
              <button key={title} type="button" className="brain-marker" data-brain-region
                style={{ '--region-color': color }} aria-label={`Highlight ${title}`}
                aria-pressed={selected === index} onClick={() => setSelected(index)}
              >
                <span /> {title}
              </button>
            ))}
          </div>
          {!available && <img className="brain-fallback" src={fallbackArt} alt="Illustrative stack of brain MRI slices" />}
          {available && !ready && <p className="brain-loading" role="status">Loading reference brain…</p>}
          {ready && <span className="brain-view-label"><ScanLine size={14} aria-hidden="true" /> MRI-based reference anatomy</span>}
          {embedded && ready && !reduced && (
            <div className="brain-scroll-guide">
              <span><ArrowDown size={14} aria-hidden="true" /> Scroll to explore</span>
              <div className="brain-scroll-progress" aria-hidden="true" style={{ '--region-color': active.color }} />
            </div>
          )}
        </div>
        <figcaption id={captionId} className="brain-toolbar">
          <span>
            {available ? <><Move size={16} aria-hidden="true" /> Drag or use the arrow keys to rotate</> : '3D view is unavailable. The tumour guide is still accessible.'}
          </span>
          {ready && (
            <div className="brain-tools">
              <button type="button" aria-pressed={separated} onClick={() => setSeparated(!separated)}>Separate anatomy</button>
              <button type="button" aria-pressed={rotating && !reduced} disabled={reduced}
                onClick={() => setRotating(!rotating)}
                aria-label="Auto-rotate"
              >
                {rotating && !reduced ? <Pause size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
              </button>
              <button type="button" aria-label="Reset view" onClick={() => scene.current?.reset()}><RotateCcw size={16} aria-hidden="true" /></button>
            </div>
          )}
        </figcaption>
      </figure>

      <section className="brain-guide" aria-labelledby={guideId}>
        <GuideHeading id={guideId}>Tumour types</GuideHeading>
        <div className="brain-options" role="group" aria-label="Choose a tumour type">
          {regions.map(({ title, color }, index) => (
            <button key={title} type="button" className="brain-option" aria-pressed={selected === index}
              style={{ '--region-color': color }} onClick={() => setSelected(index)}
            >
              <span className="brain-option-dot" /> {title} <ArrowUpRight size={15} aria-hidden="true" />
            </button>
          ))}
        </div>
        <div className="brain-description" aria-live="polite" style={{ '--region-color': active.color }}>
          <p className="brain-location">{active.location}</p>
          <DetailHeading>{active.title}</DetailHeading>
          <p>{active.description}</p>
          <a href={active.source}>Read more at the NCI <ArrowUpRight size={14} aria-hidden="true" /></a>
        </div>
        <p className="brain-note">The coloured marker shows one example location for the selected tumour type. This reference brain is for research and education.</p>
        {ready && <a className="brain-credit" href="/models/reference-brain-license.txt">Anatomy source and license</a>}
      </section>
    </div>
  );
}

export default function BrainExplorer() {
  return (
    <div id="top" className="brain-page">
      <a className="skip-link" href="#brain-explorer">Skip to brain explorer</a>
      <SiteHeader workspace />
      <main id="brain-explorer" className="brain-shell shell">
        <header className="brain-heading">
          <a className="brain-back" href="/"><ArrowLeft size={15} aria-hidden="true" /> Landing page</a>
          <h1>3D Brain Explorer</h1>
          <p>Explore the three tumour types studied in BrainScan AI.</p>
        </header>
        <BrainExperience />
      </main>
      <SiteFooter />
    </div>
  );
}
