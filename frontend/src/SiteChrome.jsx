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
  const [menuOpen, setMenuOpen] = useState(false);
  const menuButton = useRef(null);

  return (
    <header className="site-header" onKeyDown={(event) => {
      if (event.key === 'Escape' && menuOpen) {
        setMenuOpen(false);
        menuButton.current?.focus();
      }
    }}>
      <div className={`shell nav-layout${workspace ? ' workspace-nav' : ''}`}>
        <Brand />
        {!workspace && (
          <button className="mobile-menu" type="button" ref={menuButton} aria-expanded={menuOpen}
            aria-controls="main-navigation" aria-label={menuOpen ? 'Close navigation' : 'Open navigation'}
            onClick={() => setMenuOpen(!menuOpen)}
          >
            {menuOpen ? <X size={18} aria-hidden="true" /> : <Menu size={18} aria-hidden="true" />}
          </button>
        )}
        {!workspace && (
          <nav id="main-navigation" aria-label="Main navigation" className={menuOpen ? 'menu-open' : undefined}>
            <a href="#research" onClick={() => setMenuOpen(false)}>Research</a>
            <a href="#methodology" onClick={() => setMenuOpen(false)}>Methodology</a>
            <a href="#datasets" onClick={() => setMenuOpen(false)}>Datasets</a>
          </nav>
        )}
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
