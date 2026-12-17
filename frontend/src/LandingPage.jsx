import React, { useRef } from 'react';
import { ArrowDown, ArrowDownRight, ArrowRight, ArrowUpRight, Crosshair, ShieldAlert, X } from 'lucide-react';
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
    detail: 'Group exact and near-duplicate Kaggle MRI scans into clusters before splitting to reduce overlap between the training, validation and test sets.',
  },
  {
    id: 'models',
    label: 'Model comparison',
    title: 'Compare models fairly',
    image: lightSliceStack,
    alt: 'Four axial MRI slices on stacked glass plates',
    caption: 'Illustrative MRI slice stack',
    detail: 'Evaluate Custom CNN, ResNet18, MobileNetV2, ConvNeXt V2-Tiny, MedViT V2, MobileNetV4-Conv-Medium, and DINOv3 ConvNeXt-Tiny on the same frozen Kaggle splits using validation macro-F1.',
  },
  {
    id: 'explain',
    label: 'Explainability',
    title: 'Inspect model focus',
    image: heroImage,
    alt: 'Illustrative axial slice with a region highlighted in colour',
    caption: 'Illustrative saliency overlay',
    detail: 'Generate MedCAM (Grad-CAM) heatmaps to verify whether model attention highlights tumour regions rather than background borders or acquisition artifacts.',
  },
];

function Methodology() {
  return (
    <section id="methodology" className="methodology-chapter" aria-labelledby="method-title">
      <div className="methodology-heading shell">
        <h2 id="method-title" data-reveal><DecodeText text="How we test" /></h2>
      </div>
      {methods.map(({ id, label, title, detail, image, alt, caption }) => (
        <article key={id} className={`story-scene method-chapter method-${id}${id === 'models' ? ' split-story' : ''}`} aria-labelledby={`method-title-${id}`}>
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

        <section id="research" className="story-scene research-chapter split-story" aria-labelledby="research-title">
          <figure className="story-image" data-image-motion>
            <div className="story-art">
              <img src={lightSuiteImage} alt="Illustrative MRI scanner and patient bed in a sunlit imaging suite" data-anime-image="chapter" />
            </div>
            <span className="crt-signal" aria-hidden="true" />
            <figcaption>Illustrative MRI suite</figcaption>
          </figure>
          <div className="story-layout shell">
            <div className="chapter-copy" data-reveal>
              <h2 id="research-title"><DecodeText text="What happens when scans overlap?" /></h2>
              <p>Test scores can look better when the model has already seen a near-duplicate scan or another slice from the same patient during training.</p>
              <p>BrainScan AI compares image-level splits with grouped splits to measure how much this overlap affects evaluation.</p>
              <a className="chapter-link" href="#methodology">See the methodology <ArrowDown size={16} aria-hidden="true" /></a>
            </div>
          </div>
        </section>

        <Methodology />

        <section id="datasets" className="dataset-chapter" aria-labelledby="dataset-title">
          <div className="dataset-layout shell" data-reveal>
            <div className="chapter-copy">
              <h2 id="dataset-title"><DecodeText text="Kaggle MRI Benchmark." /></h2>
              <p>The original Kaggle dataset contains 7,200 MRI slices. We removed duplicates with conflicting labels and kept one slice per remaining duplicate group. That left 2,850 slices for the benchmark.</p>
            </div>
            <dl className="dataset-comparison">
              <div><dt>Original Kaggle dataset</dt><dd>7,200 MRI slices · 4 classes</dd></div>
              <div><dt>Benchmark after removing duplicates</dt><dd>2,850 slices · 2,035 training · 407 validation · 408 test</dd></div>
            </dl>
          </div>
        </section>

        <ResearchGallery />

        <section aria-labelledby="cta-title">
          <div className="landing-cta shell" data-reveal>
            <div>
              <h2 id="cta-title">Explore the MRI viewer.</h2>
              <p>Run one model or compare seven on a de-identified MRI slice.</p>
            </div>
            <div className="hero-actions">
              <a className="primary" href="/analysis/">Open MRI Analysis <ArrowUpRight size={17} aria-hidden="true" /></a>
              <a className="secondary" href="/analysis/?example=1">View example <ArrowRight size={16} aria-hidden="true" /></a>
            </div>
          </div>
        </section>
      </main>

      <SiteFooter />
    </div>
  );
}
