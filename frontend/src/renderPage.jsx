import React, { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/manrope/wght.css';
import '@fontsource/ibm-plex-mono/latin-400.css';
import './styles.css';

export function renderPage(Page) {
  createRoot(document.getElementById('root')).render(
    <StrictMode><Page /></StrictMode>,
  );
}
