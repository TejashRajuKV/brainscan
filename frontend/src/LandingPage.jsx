import React, { lazy, Suspense, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowRight, ArrowUpRight, Crosshair, ShieldAlert, X } from 'lucide-react';
import BrainSketch from './BrainSketch.jsx';
import HeroBrain from './HeroBrain.jsx';
import HeroHeadline from './HeroHeadline.jsx';
import TinyRobot from './TinyRobot.jsx';
import { LandingFooter } from './SiteChrome.jsx';
import ResearchGallery from './ResearchGallery.jsx';
import heroImage from './assets/brain-illustration.webp';
import heroSky from './assets/hero-pastel-sky.webp';
import methodologyImage from './assets/methodology-mri.webp';
import closingImage from './assets/mri-film-hand.webp';
import datasetFilm from './assets/mri-film-illustration.webp';
import { useLandingMotion } from './landingMotion.js';

const BrainExperience = lazy(() => import('./BrainExplorer.jsx').then(({ BrainExperience }) => ({
  default: BrainExperience,
})));

const methods = [
  {
    id: 'audit',
    label: 'Data audit',
    title: 'Group related scans',
    detail: 'Keep each Figshare patient in a single split. On Kaggle, group exact and near-duplicate images before splitting.',
  },
  {
    id: 'models',
    label: 'Model comparison',
    title: 'Compare models fairly',
    detail: 'Evaluate a custom CNN, ResNet18 and MobileNetV2 on the same frozen splits. Select checkpoints using validation macro-F1.',
  },
  {
    id: 'explain',
    label: 'Explainability',
    title: 'Inspect model focus',
    detail: 'Compare Grad-CAM highlights with Figshare tumour masks to see how often the highlighted regions overlap.',
  },
];

function ThemeTransition({ to, from }) {
  return <div className="theme-transition" data-theme-transition={to} data-theme-source={from} aria-hidden="true" />;
}

function trackPointer(event) {
  if (event.pointerType !== 'mouse') return;
  const surface = event.currentTarget;
  const bounds = surface.getBoundingClientRect();
  surface.style.setProperty('--pointer-x', ((event.clientX - bounds.left) / bounds.width * 2 - 1).toFixed(3));
  surface.style.setProperty('--pointer-y', ((event.clientY - bounds.top) / bounds.height * 2 - 1).toFixed(3));
}

function resetPointer(event) {
  event.currentTarget.style.removeProperty('--pointer-x');
  event.currentTarget.style.removeProperty('--pointer-y');
}

function HeroRobot() {
  const robot = useRef(null);
  const guide = useRef(null);
  const [guideOpen, setGuideOpen] = useState(false);

  useLayoutEffect(() => {
    if (!guideOpen) return;
    const bubble = guide.current;

    function positionGuide() {
      if (!bubble.matches(':popover-open')) return;
      const box = robot.current.getBoundingClientRect();
      const { clientWidth: viewportWidth, clientHeight: viewportHeight } = document.documentElement;
      const { offsetWidth: width, offsetHeight: height } = bubble;
      if (box.bottom <= 0 || box.top >= viewportHeight) {
        bubble.hidePopover();
        return;
      }
      const center = box.left + box.width / 2;
      const left = Math.max(12, Math.min(center - width / 2, viewportWidth - width - 12));
      const above = box.top >= height + 22;
      const top = above ? box.top - height - 10 : Math.max(12, Math.min(box.bottom + 10, viewportHeight - height - 12));
      bubble.style.left = `${left}px`;
      bubble.style.top = `${top}px`;
      bubble.style.setProperty('--robot-guide-tip', `${Math.max(14, Math.min(center - left, width - 14))}px`);
      bubble.dataset.placement = above ? 'above' : 'below';
    }

    positionGuide();
    window.addEventListener('resize', positionGuide);
    window.addEventListener('scroll', positionGuide, { passive: true });
    return () => {
      window.removeEventListener('resize', positionGuide);
      window.removeEventListener('scroll', positionGuide);
    };
  }, [guideOpen]);

  function openGuide(event) {
    const button = event.currentTarget;
    if (guide.current.matches(':popover-open')) {
      guide.current.hidePopover();
      return;
    }
    guide.current.showPopover({ source: button });
    setGuideOpen(true);
    guide.current.querySelector('a').focus({ preventScroll: true });
  }

  return (
    <div className="hero-robot">
      <button type="button" className="hero-robot-trigger" ref={robot}
        aria-haspopup="dialog" aria-controls="robot-guide" aria-expanded={guideOpen} onClick={openGuide}
      >
        <TinyRobot />
        Quick guide
      </button>
      <div id="robot-guide" ref={guide} className="robot-guide" popover="auto" role="dialog"
        aria-labelledby="robot-guide-title" onToggle={(event) => setGuideOpen(event.currentTarget.matches(':popover-open'))}
      >
        <div className="robot-guide-header">
          <h2 id="robot-guide-title">Where would you like to go?</h2>
          <button type="button" aria-label="Close robot guide" onClick={() => {
            guide.current.hidePopover();
            robot.current?.focus({ preventScroll: true });
          }}>
            <X size={16} aria-hidden="true" />
          </button>
        </div>
        <div className="robot-guide-links" onClick={(event) => {
          if (event.target.closest('a')) guide.current.hidePopover();
        }}>
          <a href="/analysis/?example=1">Try an example MRI <ArrowUpRight size={15} aria-hidden="true" /></a>
          <a href="#brain-model">Explore the 3D brain <ArrowRight size={15} aria-hidden="true" /></a>
          <a href="#methodology">See how we test <ArrowRight size={15} aria-hidden="true" /></a>
        </div>
      </div>
    </div>
  );
}

function InlineBrainExplorer() {
  const section = useRef(null);
  const [nearViewport, setNearViewport] = useState(false);

  useEffect(() => {
    const element = section.current;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      setNearViewport(true);
      observer.disconnect();
    }, { rootMargin: '400px 0px' });
    observer.observe(element);
    if (window.location.hash === '#brain-model') element.scrollIntoView({ behavior: 'instant' });
    return () => observer.disconnect();
  }, []);

  const loading = <p className="brain-inline-placeholder" role="status">Loading the 3D brain model…</p>;

  return (
    <section id="brain-model" className="brain-inline light-section" ref={section} aria-labelledby="inline-brain-title">
      <div className="shell brain-inline-sheet">
        <div className="brain-inline-heading">
          <div>
            <h2 id="inline-brain-title">3D Brain Explorer</h2>
            <p>Explore where each of the three tumour types can appear.</p>
          </div>
          <a className="chapter-link" href="/brain/">Open dedicated view <ArrowUpRight size={16} aria-hidden="true" /></a>
        </div>
        {nearViewport ? <Suspense fallback={loading}><BrainExperience embedded /></Suspense> : loading}
      </div>
    </section>
  );
}

function Methodology() {
  return (
    <section id="methodology" className="methodology-chapter" data-image-motion aria-labelledby="method-title">
      <div className="methodology-grid">
        <header className="method-panel methodology-heading" data-reveal="panel">
          <h2 id="method-title">How we test</h2>
          <p>We compare how MRI models perform when related scans are kept together, then check which parts of the image influence their predictions.</p>
        </header>
        <figure className="methodology-art">
          <img src={methodologyImage} alt="Illustrative axial brain MRI in black-and-white halftone" loading="lazy" />
        </figure>
        {methods.map(({ id, label, title, detail }) => (
          <article key={id} className={`method-panel method-panel-${id}`} data-reveal="panel" aria-labelledby={`method-title-${id}`}>
            <p className="eyebrow">{label}</p>
            <h3 id={`method-title-${id}`}>{title}</h3>
            <p>{detail}</p>
            {id === 'explain' && <a href="#brain-model">Explore the 3D brain <ArrowUpRight size={16} aria-hidden="true" /></a>}
          </article>
        ))}
        <div className="methodology-film-slot" data-film-start aria-hidden="true" />
      </div>
    </section>
  );
}

function DatasetStory() {
  return (
    <div className="dataset-story" data-film-bridge>
      <Methodology />
      <ThemeTransition to="light" from="methodology" />
      <section id="datasets" className="dataset-chapter light-section" aria-labelledby="dataset-title">
        <div className="dataset-layout shell">
          <div className="chapter-copy">
            <h2 id="dataset-title">Two dataset tracks.</h2>
            <p>Figshare provides patient IDs and tumour masks. Kaggle includes a no-tumour class and supports a separate duplicate audit.</p>
            <a className="chapter-link" href="/analysis/?tab=datasets">Open Dataset Lab <ArrowRight size={16} aria-hidden="true" /></a>
          </div>
          <figure className="dataset-film-slot" data-film-end>
            <img className="dataset-film" src={datasetFilm} alt="Illustrative film with four brain MRI slices"
              width="1536" height="1024" loading="lazy" />
          </figure>
          <dl className="dataset-comparison">
            <div><dt>Figshare</dt><dd>Three tumour classes · patient-level grouping</dd></div>
            <div><dt>Kaggle</dt><dd>Four classes · duplicate-group splitting</dd></div>
          </dl>
        </div>
      </section>
    </div>
  );
}

export default function LandingPage() {
  const pageRef = useRef(null);
  const inspectionRef = useRef(null);
  const inspectButtonRef = useRef(null);
  useLandingMotion(pageRef);

  return (
    <div id="top" className="landing" ref={pageRef}>
      <a className="skip-link" href="#main">Skip to main content</a>

      <main id="main">
        <section id="cute-sci-fi" className="hero" aria-labelledby="hero-title" onPointerMove={trackPointer} onPointerLeave={resetPointer}>
          <div className="hero-backdrop" aria-hidden="true">
            <img className="hero-sky" src={heroSky} alt="" decoding="async" />
          </div>
          <div className="hero-inner shell">
            <div className="hero-copy">
              <HeroBrain />
              <p className="eyebrow hero-eyebrow">MRI classification research</p>
              <HeroHeadline />
              <div className="hero-actions">
                <a className="primary" href="/analysis/">Open MRI Analysis <ArrowUpRight size={17} aria-hidden="true" /></a>
                <button className="hero-inspect" type="button" ref={inspectButtonRef} aria-haspopup="dialog"
                  onClick={() => inspectionRef.current.showModal()}
                >
                  <Crosshair size={17} aria-hidden="true" /> Inspect scan
                </button>
                <HeroRobot />
              </div>
              <p className="clinical-note"><ShieldAlert size={15} aria-hidden="true" /> Research prototype · not for clinical use</p>
              <a className="hero-scroll" href="#research"><ArrowDown size={16} aria-hidden="true" /> Explore the research</a>
            </div>
          </div>
        </section>

        <dialog className="scan-inspection" ref={inspectionRef} aria-labelledby="inspection-title"
          onClose={() => inspectButtonRef.current.focus({ preventScroll: true })}
        >
          <div className="inspection-header">
            <p className="eyebrow">Scan inspection</p>
            <form method="dialog">
              <button className="icon-button" aria-label="Close scan inspection" autoFocus><X size={20} aria-hidden="true" /></button>
            </form>
          </div>
          <figure className="inspection-scan" onPointerMove={trackPointer} onPointerLeave={resetPointer}>
            <img src={heroImage} alt="Axial MRI illustration with a region marked in colour" loading="lazy" />
          </figure>
          <div className="inspection-copy">
            <h2 id="inspection-title">What does the colour show?</h2>
            <p>The coloured region illustrates how a Grad-CAM overlay can highlight areas that influence a prediction. This image contains no model prediction.</p>
            <a className="chapter-link" href="/analysis/?example=1">Open example in MRI Analysis <ArrowUpRight size={16} aria-hidden="true" /></a>
          </div>
        </dialog>

        <section id="research" className="research-chapter light-section" aria-labelledby="research-title">
          <div className="research-layout shell">
            <div className="chapter-copy">
              <p className="eyebrow">The research question</p>
              <h2 id="research-title">What happens when scans overlap?</h2>
              <p>Test scores can look better when the model has already seen a near-duplicate scan or another slice from the same patient during training.</p>
              <p>BrainScan AI compares image-level splits with grouped splits to measure how much this overlap affects evaluation.</p>
              <a className="chapter-link" href="#methodology">See the methodology <ArrowDown size={16} aria-hidden="true" /></a>
            </div>
            <div className="research-split">
              <table>
                <caption>Two slices from one patient</caption>
                <thead>
                  <tr><th scope="col">Split method</th><th scope="col">Training</th><th scope="col">Test</th></tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Image-level split</th>
                    <td><span className="research-slice"><Crosshair aria-hidden="true" /> Slice 1</span></td>
                    <td><span className="research-slice"><Crosshair aria-hidden="true" /> Slice 2</span></td>
                  </tr>
                  <tr>
                    <th scope="row">Patient-level split</th>
                    <td>
                      <span className="research-slice"><Crosshair aria-hidden="true" /> Slice 1</span>
                      <span className="research-slice"><Crosshair aria-hidden="true" /> Slice 2</span>
                    </td>
                    <td className="research-split-empty">None from this patient</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </section>

        <BrainSketch />
        <InlineBrainExplorer />
        <ThemeTransition to="methodology" />
        <DatasetStory />

        <ResearchGallery />

        <section id="mri-viewer" className="landing-cta light-section" aria-labelledby="cta-title">
          <div className="landing-cta-copy">
            <h2 id="cta-title">Explore the MRI viewer.</h2>
            <p>Open the analysis workspace to preview your own MRI image or start with the illustrative scan.</p>
            <div className="landing-cta-actions">
              <a className="primary" href="/analysis/">Open MRI Analysis <ArrowUpRight size={17} aria-hidden="true" /></a>
              <a className="landing-cta-example" href="/analysis/?example=1">View example scan <ArrowRight size={16} aria-hidden="true" /></a>
            </div>
          </div>
          <figure className="landing-cta-art" data-image-motion>
            <img src={closingImage} alt="Illustration of a hand holding up a film with four brain MRI slices" loading="lazy" />
          </figure>
        </section>
      </main>

      <LandingFooter />
    </div>
  );
}
