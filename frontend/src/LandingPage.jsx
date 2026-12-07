import React, { useRef } from 'react';
import { ArrowDown, ArrowDownRight, ArrowRight, ArrowUpRight, Crosshair, RotateCcw, ShieldAlert, X } from 'lucide-react';
import { SiteFooter, SiteHeader } from './SiteChrome.jsx';
import ResearchGallery from './ResearchGallery.jsx';
import DecodeText from './DecodeText.jsx';
import heroImage from './assets/brain-illustration.webp';
import auditImage from './assets/mri-film-illustration.webp';
import suiteImage from './assets/mri-suite.webp';
import lightSuiteImage from './assets/mri-suite-light.webp';
import lightSliceStack from './assets/mri-slice-stack-light.webp';
import { useLandingMotion } from './landingMotion.js';

const methods = [
  {
    id: 'audit',
    label: 'Data audit',
    title: 'Group related scans',
    image: auditImage,
    alt: 'MRI film showing four illustrative axial slices',
    caption: 'Illustrative MRI film',
    detail: 'Keep each Figshare patient in a single split. On Kaggle, group exact and near-duplicate images before splitting.',
  },
  {
    id: 'models',
    label: 'Model comparison',
    title: 'Compare models fairly',
    image: lightSliceStack,
    alt: 'Four axial MRI slices on stacked glass plates',
    caption: 'Illustrative MRI slice stack',
    detail: 'Evaluate a custom CNN, ResNet18 and MobileNetV2 on the same frozen splits. Select checkpoints using validation macro-F1.',
  },
  {
    id: 'explain',
    label: 'Explainability',
    title: 'Inspect model focus',
    image: heroImage,
    alt: 'Illustrative axial slice with a region highlighted in colour',
    caption: 'Illustrative saliency overlay',
    detail: 'Compare Grad-CAM highlights with Figshare tumour masks to see how often the highlighted regions overlap.',
  },
];

function ThemeTransition({ to }) {
  return <div className="theme-transition" data-theme-transition={to} aria-hidden="true" />;
}

function Methodology() {
  return (
    <section id="methodology" className="methodology-chapter" aria-labelledby="method-title">
      <div className="methodology-heading shell">
        <h2 id="method-title" data-reveal><DecodeText text="How we test" /></h2>
      </div>
      {methods.map(({ id, label, title, detail, image, alt, caption }) => (
        <React.Fragment key={id}>
          {id !== 'audit' && <ThemeTransition to={id === 'models' ? 'light' : 'dark'} />}
          <article className={`story-scene method-chapter method-${id}${id === 'models' ? ' light-section light-story' : ''}`} aria-labelledby={`method-title-${id}`}>
            <figure className="story-image" data-image-motion>
              <div className="story-art">
                <img src={image} alt={alt} loading="lazy" data-anime-image="chapter" />
                {id === 'audit' && <span className="film-markers" aria-hidden="true" />}
                {id === 'explain' && <span className="focus-target" aria-hidden="true" />}
              </div>
              {id === 'audit' && <span className="chapter-scan" aria-hidden="true" />}
              <span className="crt-signal" aria-hidden="true" />
              <figcaption>{caption}</figcaption>
            </figure>
            <div className="story-layout shell">
              <div className="method-copy chapter-copy" data-reveal>
                <p className="eyebrow">{label}</p>
                <h3 id={`method-title-${id}`}><DecodeText text={title} /></h3>
                <p>{detail}</p>
              </div>
            </div>
          </article>
        </React.Fragment>
      ))}
    </section>
  );
}

export default function LandingPage() {
  const pageRef = useRef(null);
  const heroRef = useRef(null);
  const canvasRef = useRef(null);
  const inspectionRef = useRef(null);
  const hotspotRef = useRef(null);
  useLandingMotion(pageRef, heroRef, canvasRef);

  function replayIntro() {
    const introAnimations = ['arrive', 'title-reveal', 'scene-reveal', 'hero-scan'];
    for (const animation of heroRef.current.getAnimations({ subtree: true })) {
      if (!introAnimations.includes(animation.animationName)) continue;
      animation.currentTime = 0;
      animation.play();
    }
  }

  return (
    <div id="top" className="landing" ref={pageRef}>
      <a className="skip-link" href="#main">Skip to main content</a>
      <SiteHeader />

      <main id="main">
        <section className="hero" aria-labelledby="hero-title" ref={heroRef}>
          <figure className="hero-figure">
            <div className="hero-scene">
              <img src={heroImage} alt="Illustrative axial MRI with a warm-coloured region highlighted" fetchPriority="high" />
              <div className="scene-orbit" aria-hidden="true" />
              <span className="hero-scan" aria-hidden="true" />
              <button type="button" className="hero-hotspot" ref={hotspotRef} aria-haspopup="dialog"
                onClick={() => inspectionRef.current.showModal()}
              >
                <span className="hotspot-core"><Crosshair size={19} strokeWidth={1.7} aria-hidden="true" /></span>
                <span className="hotspot-label">Inspect scan</span>
              </button>
            </div>
            <img className="hero-transition" src={suiteImage} alt="" aria-hidden="true" />
            <figcaption>Illustrative axial scan <ArrowDownRight size={13} aria-hidden="true" /></figcaption>
          </figure>
          <canvas className="hero-particles" ref={canvasRef} aria-hidden="true" />
          <div className="hero-inner shell">
            <div className="hero-copy">
              <p className="eyebrow hero-eyebrow"><span /> MRI classification research</p>
              <h1 id="hero-title"><span>See beyond</span><br /><em>the score.</em></h1>
              <p className="hero-summary">Explore how data leakage affects brain tumour classification and what models focus on in MRI scans.</p>
              <div className="hero-actions">
                <a className="primary" href="/analysis/">Open MRI Analysis <ArrowUpRight size={17} aria-hidden="true" /></a>
                <button className="secondary replay-intro" type="button" onClick={replayIntro}>
                  <RotateCcw size={15} aria-hidden="true" /> Replay intro
                </button>
              </div>
              <p className="clinical-note"><ShieldAlert size={15} aria-hidden="true" /> Research prototype · not for clinical use</p>
            </div>
            <a className="hero-scroll" href="#research"><ArrowDown size={16} aria-hidden="true" /> Explore the research</a>
          </div>
        </section>

        <dialog className="scan-inspection" ref={inspectionRef} aria-labelledby="inspection-title"
          onClose={() => hotspotRef.current.focus({ preventScroll: true })}
        >
          <div className="inspection-header">
            <p className="eyebrow">Scan inspection</p>
            <form method="dialog">
              <button className="icon-button" aria-label="Close scan inspection" autoFocus><X size={20} aria-hidden="true" /></button>
            </form>
          </div>
          <img src={heroImage} alt="Axial MRI illustration with a region marked in colour" loading="lazy" />
          <div className="inspection-copy">
            <h2 id="inspection-title">What does the colour show?</h2>
            <p>The coloured region illustrates how a Grad-CAM overlay can highlight areas that influence a prediction. This image contains no model prediction.</p>
            <a className="chapter-link" href="/analysis/?example=1">Open example in MRI Analysis <ArrowUpRight size={16} aria-hidden="true" /></a>
          </div>
        </dialog>

        <ThemeTransition to="light" />
        <section id="research" className="story-scene research-chapter light-section light-story" aria-labelledby="research-title">
          <figure className="story-image" data-image-motion>
            <div className="story-art">
              <img src={lightSuiteImage} alt="Illustrative MRI scanner and patient bed in a sunlit imaging suite" data-anime-image="chapter" />
            </div>
            <span className="crt-signal" aria-hidden="true" />
            <figcaption>Illustrative MRI suite</figcaption>
          </figure>
          <div className="story-layout shell">
            <div className="chapter-copy" data-reveal>
              <p className="eyebrow">The research question</p>
              <h2 id="research-title"><DecodeText text="What happens when scans overlap?" /></h2>
              <p>Test scores can look better when the model has already seen a near-duplicate scan or another slice from the same patient during training.</p>
              <p>BrainScan AI compares image-level splits with grouped splits to measure how much this overlap affects evaluation.</p>
              <a className="chapter-link" href="#methodology">See the methodology <ArrowDown size={16} aria-hidden="true" /></a>
            </div>
          </div>
        </section>

        <ThemeTransition to="dark" />
        <Methodology />

        <ThemeTransition to="light" />
        <section id="datasets" className="dataset-chapter light-section" aria-labelledby="dataset-title">
          <div className="dataset-layout shell" data-reveal>
            <div className="chapter-copy">
              <h2 id="dataset-title"><DecodeText text="Two dataset tracks." /></h2>
              <p>Figshare provides patient IDs and tumour masks. Kaggle includes a no-tumour class and supports a separate duplicate audit.</p>
              <a className="chapter-link" href="/analysis/?tab=datasets">Open Dataset Lab <ArrowRight size={16} aria-hidden="true" /></a>
            </div>
            <dl className="dataset-comparison">
              <div><dt>Figshare</dt><dd>Three tumour classes · patient-level grouping</dd></div>
              <div><dt>Kaggle</dt><dd>Four classes · duplicate-group splitting</dd></div>
            </dl>
          </div>
        </section>

        <ThemeTransition to="dark" />
        <ResearchGallery />

        <ThemeTransition to="light" />
        <section className="light-section" aria-labelledby="cta-title">
          <div className="landing-cta shell" data-reveal>
            <div>
              <h2 id="cta-title">Explore the MRI viewer.</h2>
              <p>Preview a local image or open the illustrative scan.</p>
            </div>
            <div className="hero-actions">
              <a className="primary" href="/analysis/">Open MRI Analysis <ArrowUpRight size={17} aria-hidden="true" /></a>
              <a className="secondary" href="/analysis/?example=1">View example <ArrowRight size={16} aria-hidden="true" /></a>
            </div>
          </div>
        </section>
        <ThemeTransition to="dark" />
      </main>

      <SiteFooter />
    </div>
  );
}
