import React, { useRef, useState } from 'react';
import { ArrowUp, ArrowUpRight, Crosshair, Menu, X } from 'lucide-react';

function Brand() {
  return (
    <a className="brand" href="/" aria-label="BrainScan AI home">
      <span className="brand-icon"><Crosshair size={19} strokeWidth={1.7} /></span>
      <span>BrainScan<span className="brand-ai"> AI</span></span>
    </a>
  );
}

export function SiteHeader({ workspace = false }) {
  const overview = workspace ? '/' : '';
  const [menuOpen, setMenuOpen] = useState(false);
  const menuButton = useRef(null);

  return (
    <header className="site-header" onKeyDown={(event) => {
      if (event.key === 'Escape' && menuOpen) {
        setMenuOpen(false);
        menuButton.current?.focus();
      }
    }}>
      <div className="shell nav-layout">
        <Brand />
        {!workspace && (
          <button className="mobile-menu" type="button" ref={menuButton} aria-expanded={menuOpen}
            aria-controls="main-navigation" aria-label={menuOpen ? 'Close navigation' : 'Open navigation'}
            onClick={() => setMenuOpen(!menuOpen)}
          >
            {menuOpen ? <X size={18} aria-hidden="true" /> : <Menu size={18} aria-hidden="true" />}
          </button>
        )}
        <nav id="main-navigation" aria-label="Main navigation" className={menuOpen ? 'menu-open' : undefined}>
          <a href={`${overview}#research`} onClick={() => setMenuOpen(false)}>Research</a>
          <a href={`${overview}#brain-model`} onClick={() => setMenuOpen(false)}>3D Brain</a>
          <a href={`${overview}#methodology`} onClick={() => setMenuOpen(false)}>Methodology</a>
          <a href={`${overview}#datasets`} onClick={() => setMenuOpen(false)}>Datasets</a>
        </nav>
        {workspace ? (
          <a href="/" className="nav-action">Project overview <ArrowUpRight size={16} aria-hidden="true" /></a>
        ) : (
          <a href="/analysis/" className="nav-action">Open analysis <ArrowUpRight size={16} aria-hidden="true" /></a>
        )}
      </div>
    </header>
  );
}

export function SiteFooter() {
  return (
    <footer className="site-footer shell">
      <Brand />
      <p>Research prototype · not for clinical use</p>
      <a href="#top" className="back-top">Back to top <ArrowUp size={14} aria-hidden="true" /></a>
    </footer>
  );
}

export function LandingFooter() {
  return (
    <footer id="footer" className="landing-footer">
      <div className="shell">
        <div className="landing-footer-grid">
          <div className="landing-footer-about">
            <Brand />
            <p>A research project on data leakage and explainability in brain MRI classification.</p>
          </div>
          <nav aria-labelledby="footer-project">
            <h2 id="footer-project">Project</h2>
            <ul>
              <li><a href="#research">Research question</a></li>
              <li><a href="#methodology">Methodology</a></li>
              <li><a href="#datasets">Datasets</a></li>
              <li><a href="https://github.com/TejashRajuKV/brainscan">GitHub repository <ArrowUpRight size={14} aria-hidden="true" /></a></li>
            </ul>
          </nav>
          <nav aria-labelledby="footer-workspace">
            <h2 id="footer-workspace">Workspace</h2>
            <ul>
              <li><a href="/analysis/">MRI Analysis <ArrowUpRight size={14} aria-hidden="true" /></a></li>
              <li><a href="#brain-model">3D Brain Explorer</a></li>
              <li><a href="/analysis/?tab=models">Model Lab <ArrowUpRight size={14} aria-hidden="true" /></a></li>
              <li><a href="/analysis/?tab=datasets">Dataset Lab <ArrowUpRight size={14} aria-hidden="true" /></a></li>
            </ul>
          </nav>
        </div>
        <div className="landing-footer-bottom">
          <p>Research prototype · not for clinical use</p>
          <a href="#top" className="back-top">Back to top <ArrowUp size={14} aria-hidden="true" /></a>
        </div>
      </div>
    </footer>
  );
}
