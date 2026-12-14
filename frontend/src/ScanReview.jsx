import React, { useState } from 'react';

const root = '/research-samples/';
const figshare = 'https://figshare.com/articles/dataset/brain_tumor_dataset/1512427';

export const researchSamples = [
  {
    id: 'figshare-brain', title: 'Annotated brain MRI', note: 'Figshare glioma · recorded outline available',
    source: figshare, outline: `${root}figshare-brain-outline.png`,
  },
  {
    id: 'cardiac-mri', title: 'Cardiac MRI', note: 'Public sample for testing the input screen',
    source: 'https://commons.wikimedia.org/wiki/File:Short_axis_tags.gif',
  },
  {
    id: 'figshare-failure', title: 'Known classification error', note: 'The recorded label is meningioma. The Figshare Custom CNN predicted pituitary.',
    source: figshare, outline: `${root}figshare-failure-outline.png`, task: 'type', model: 'figshare/cnn',
  },
].map((item) => ({ ...item, image: `${root}${item.id}.png` }));

export function ScanGallery({ onRun, kaggleOnly = false }) {
  return (
    <section className="sample-gallery" aria-labelledby="sample-gallery-title">
      <h3 id="sample-gallery-title">Runnable samples</h3>
      <div className="sample-grid">
        {researchSamples.filter((item) => !kaggleOnly || item.id === 'cardiac-mri').map((item) => <article key={item.id}>
          <img src={item.image} alt="" loading="lazy" />
          <div>
            <button type="button" className="text-button" onClick={() => onRun(item)}>Run {item.title.toLowerCase()}</button>
            <p>{item.note}</p>
            <a href={item.source} target="_blank" rel="noreferrer">Image source</a>
          </div>
        </article>)}
      </div>
    </section>
  );
}

export function SegmentationViewer({ result, outline }) {
  const [opacity, setOpacity] = useState(55);
  const [split, setSplit] = useState(false);
  const [splitPosition, setSplitPosition] = useState(50);
  const [showOutline, setShowOutline] = useState(false);
  const png = (value) => `data:image/png;base64,${value}`;
  return (
    <div className="segmentation-review">
      <div className="segmentation-image" style={{ '--scan-split': `${splitPosition}%` }}>
        <img src={png(result.base_png_base64)} alt="Original grayscale MRI slice" />
        <div className={`segmentation-layers${split ? ' is-split' : ''}`}>
          <img src={png(result.mask_png_base64)} alt="U-Net predicted mask" style={{ opacity: opacity / 100 }} />
          {outline && showOutline && <img src={outline} alt="Recorded Figshare tumour outline" />}
        </div>
        {split && <div className="segmentation-divider" aria-hidden="true" />}
      </div>
      {split && <p className="segmentation-labels"><span>Original</span><span>Overlays</span></p>}
      <div className="segmentation-controls">
        <label>Mask opacity <span>{opacity}%</span>
          <input type="range" min="0" max="100" value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} />
        </label>
        <button className="overlay-button" type="button" aria-pressed={split} onClick={() => setSplit(!split)}>Split view</button>
        {split && <label>Split position
          <input type="range" min="0" max="100" value={splitPosition} onChange={(event) => setSplitPosition(Number(event.target.value))} />
        </label>}
        {outline && <button className="overlay-button" type="button" aria-pressed={showOutline}
          onClick={() => setShowOutline(!showOutline)}>Recorded tumour outline</button>}
        <p>Blue · U-Net mask{outline && showOutline ? '  /  Orange · recorded outline' : ''}</p>
      </div>
    </div>
  );
}
