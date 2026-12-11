const cerebrum = 'M190,262 C176,190 228,118 330,92 C430,66 560,72 650,128 C716,170 742,248 712,304 C700,332 668,346 636,346 C604,346 590,334 566,346 C530,368 470,376 420,366 C380,358 350,346 322,342 C290,338 262,328 238,306 C210,296 194,282 190,262 Z';
const cerebellum = 'M560,352 C600,374 682,382 702,350 C718,368 692,414 630,420 C580,424 540,402 536,374 Z';
const brainstem = 'M470,372 C462,412 466,442 478,474 L514,474 C522,442 524,406 520,372';
const inkColor = '#202622';

export const sketchRegions = [
  {
    id: 'frontal', name: 'Frontal lobe', color: '#f5c3aa', shade: '#e7a58c',
    wash: 'M150,44 H470 V65 C482,142 452,210 438,285 C400,292 354,300 318,300 L273,390 H150 Z',
    label: [58, 150], anchor: [250, 190], detail: 'Helps with planning, speech and voluntary movement.',
  },
  {
    id: 'parietal', name: 'Parietal lobe', color: '#f9df99', shade: '#ddb576',
    wash: 'M470,44 H661 L640,135 C620,190 630,240 660,300 C626,274 590,258 560,250 C520,269 476,279 438,285 C452,210 482,142 470,65 Z',
    label: [520, 36], anchor: [548, 120], detail: 'Processes touch and helps you sense where your body is in space.',
  },
  {
    id: 'occipital', name: 'Occipital lobe', color: '#dcd0f1', shade: '#b9a8da',
    wash: 'M661,44 H780 V430 H668 L660,300 C630,240 620,190 640,135 Z',
    label: [746, 196], anchor: [704, 206], detail: 'Processes visual information from the eyes.',
  },
  {
    id: 'temporal', name: 'Temporal lobe', color: '#c0e2d5', shade: '#84bbb1',
    wash: 'M273,390 L318,300 C354,300 400,292 438,285 C476,279 520,269 560,250 C590,258 626,274 660,300 L668,430 H273 Z',
    label: [66, 388], anchor: [360, 340], detail: 'Supports hearing, language comprehension and memory.',
  },
  {
    id: 'cerebellum', name: 'Cerebellum', color: '#cadff0', shade: '#90b2d4',
    label: [706, 450], anchor: [650, 404], detail: 'Helps coordinate movement, balance and posture.',
  },
  {
    id: 'brainstem', name: 'Brainstem', color: '#e4dfe9', shade: '#bbb2ca',
    label: [228, 466], anchor: [466, 446], detail: 'Connects the brain to the spinal cord and helps regulate breathing and heart rate.',
  },
];

export function createBrainSketch(svg, instance, onComplete) {
  const layer = (name) => svg.querySelector(`[data-sketch-layer="${name}"]`);
  const base = layer('base');
  const washes = layer('washes');
  const lines = layer('lines');
  const labels = layer('labels');
  const network = layer('network');
  const pulses = layer('pulses');
  const grain = layer('grain');
  const outline = layer('outline');
  outline.setAttribute('d', cerebrum);

  function add(parent, tag, attributes) {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    parent.append(element);
    return element;
  }

  function ink(parent, d, delay, duration, thin = false, fill = 'none') {
    const path = add(parent, 'path', { d, pathLength: 1, class: thin ? 'sketch-ink sketch-ink-thin' : 'sketch-ink', fill });
    path.style.setProperty('--draw-delay', `${delay}s`);
    path.style.setProperty('--draw-duration', `${duration}s`);
    return path;
  }

  let seed = 14;
  function random() {
    seed = (seed * 9301 + 49297) % 233280;
    return seed / 233280;
  }

  const regionFill = (id) => `url(#${instance}-${id}-wash)`;
  const stem = ink(base, brainstem, 3.4, 1.6, false, regionFill('brainstem'));
  const balance = ink(base, cerebellum, 3, 1.8, false, regionFill('cerebellum'));
  stem.dataset.sketchRegion = 'brainstem';
  balance.dataset.sketchRegion = 'cerebellum';
  const brain = ink(base, cerebrum, .4, 2.8, false, '#fffcf5');
  const inside = (x, y) => brain.isPointInFill(new DOMPoint(x, y));
  ink(lines, cerebrum, .4, 2.8);

  for (let index = 0; index < 9; index++) {
    const y = 366 + index * 6.2;
    const left = 548 + index * 2;
    const right = 700 - index * 4;
    ink(lines, `M${left},${y} Q${(left + right) / 2},${y + 10} ${right},${y - 2}`, 4.2 + index * .08, 1, true);
  }
  ink(lines, 'M318,300 C354,300 400,292 438,285 C476,279 520,269 560,250', 1.8, 1.8);
  ink(lines, 'M473,86 C478,148 451,214 438,285', 2.2, 1.6);
  ink(lines, 'M640,135 C620,190 630,240 660,300', 2.6, 1.5);

  // Keep the original seeded pencil folds inside the cerebrum.
  for (let made = 0, tries = 0; made < 40 && tries < 900; tries++) {
    let x = 200 + random() * 520;
    let y = 90 + random() * 270;
    if (!inside(x, y)) continue;
    let angle = random() * 6.28;
    let path = `M${x.toFixed(1)},${y.toFixed(1)}`;
    let valid = true;
    for (let segment = 0; segment < 3; segment++) {
      angle += (random() - .5) * 1.6;
      const length = 18 + random() * 16;
      const nextX = x + Math.cos(angle) * length;
      const nextY = y + Math.sin(angle) * length;
      const side = segment % 2 ? 1 : -1;
      const curveX = (x + nextX) / 2 + Math.cos(angle + 1.57) * (8 + random() * 8) * side;
      const curveY = (y + nextY) / 2 + Math.sin(angle + 1.57) * (8 + random() * 8) * side;
      if (!inside(nextX, nextY) || !inside(curveX, curveY)) {
        valid = false;
        break;
      }
      path += ` Q${curveX.toFixed(1)},${curveY.toFixed(1)} ${nextX.toFixed(1)},${nextY.toFixed(1)}`;
      x = nextX;
      y = nextY;
    }
    if (valid) {
      ink(lines, path, 2.8 + made * .05, 1.3, true);
      made++;
    }
  }

  sketchRegions.forEach((region, index) => {
    if (region.wash) {
      const fill = regionFill(region.id);
      const wash = add(washes, 'path', { d: region.wash, fill, stroke: fill, 'stroke-width': .8, class: 'sketch-fade', 'data-sketch-region': region.id });
      wash.style.setProperty('--draw-delay', `${5.4 + index * .35}s`);
    }
    const [x, y] = region.label;
    const [anchorX, anchorY] = region.anchor;
    const start = x < anchorX ? x + region.name.length * 8.8 + 6 : x - 6;
    const label = add(labels, 'g', { class: 'sketch-fade', 'data-region-label': region.id });
    label.style.setProperty('--draw-delay', `${6.6 + index * .35}s`);
    add(label, 'path', { d: `M${start},${y - 6} Q${(start + anchorX) / 2},${(y + anchorY) / 2 - 14} ${anchorX},${anchorY}`, fill: 'none', stroke: inkColor, 'stroke-width': 1.6, 'stroke-dasharray': '3 4' });
    add(label, 'circle', { cx: anchorX, cy: anchorY, r: 7.5, fill: region.color, class: 'sketch-region-halo' });
    add(label, 'circle', { cx: anchorX, cy: anchorY, r: 3.4, fill: inkColor });
    add(label, 'text', { x, y, 'font-size': 17 }).textContent = region.name;
  });

  const neurons = [];
  for (let tries = 0; neurons.length < 34 && tries < 4000; tries++) {
    const x = 215 + random() * 500;
    const y = 100 + random() * 250;
    if (!inside(x, y) || !inside(x + 10, y) || !inside(x - 10, y) || !inside(x, y + 10) || !inside(x, y - 10)) continue;
    if (neurons.some((node) => Math.hypot(node.x - x, node.y - y) < 44)) continue;
    neurons.push({ x, y, links: [], flash: -1000 });
  }

  const seen = new Set();
  neurons.forEach((from, index) => {
    const neighbours = neurons.map((to, other) => ({ to, other, distance: Math.hypot(from.x - to.x, from.y - to.y) }))
      .filter(({ other }) => other !== index)
      .sort((a, b) => a.distance - b.distance)
      .slice(0, 3);
    for (const { to, other, distance } of neighbours) {
      const key = index < other ? `${index}-${other}` : `${other}-${index}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const mx = (from.x + to.x) / 2 + (random() - .5) * 18;
      const my = (from.y + to.y) / 2 + (random() - .5) * 18;
      add(network, 'path', { d: `M${from.x},${from.y} Q${mx},${my} ${to.x},${to.y}`, fill: 'none', stroke: '#687c98', 'stroke-width': 1.1, opacity: .54 });
      from.links.push({ to, mx, my, distance });
      to.links.push({ to: from, mx, my, distance });
    }
  });
  neurons.forEach((node) => {
    node.dot = add(network, 'circle', { cx: node.x, cy: node.y, r: 3.6, fill: '#fff', stroke: '#52677f', 'stroke-width': 1.3 });
  });

  let frame = 0;
  let elapsed = 0;
  let previous = 0;
  let nextSpark = 9000;
  let grainIndex = -1;
  let running = false;
  const sparks = [];

  function fire(from, depth) {
    from.flash = elapsed;
    if (!depth || !from.links.length) return;
    const link = from.links[Math.floor(random() * from.links.length)];
    const dot = add(pulses, 'circle', { cx: from.x, cy: from.y, r: 4.4, fill: '#cb5139', stroke: '#fff', 'stroke-width': 1 });
    sparks.push({ ...link, from, dot, start: elapsed, depth });
  }

  function tick(now) {
    if (previous) elapsed += Math.min(now - previous, 64);
    previous = now;
    const pencilFrame = Math.floor(elapsed / 170) % 3;
    if (pencilFrame !== grainIndex) {
      grainIndex = pencilFrame;
      grain.setAttribute('seed', [3, 7, 11][grainIndex]);
    }
    if (elapsed >= nextSpark && elapsed < 12800 && neurons.length) {
      fire(neurons[Math.floor(random() * neurons.length)], 3);
      nextSpark = elapsed + 650 + random() * 350;
    }
    for (let index = sparks.length - 1; index >= 0; index--) {
      const { from, to, mx, my, distance, dot, start, depth } = sparks[index];
      const t = (elapsed - start) / (350 + distance * 5);
      if (t >= 1) {
        dot.remove();
        sparks.splice(index, 1);
        fire(to, depth - 1);
      } else {
        const u = 1 - t;
        dot.setAttribute('cx', u * u * from.x + 2 * u * t * mx + t * t * to.x);
        dot.setAttribute('cy', u * u * from.y + 2 * u * t * my + t * t * to.y);
      }
    }
    if (elapsed >= 8900) {
      for (const { dot, flash } of neurons) dot.setAttribute('fill', elapsed - flash < 360 ? '#ffbc69' : '#fff');
    }
    if (elapsed < 15800) {
      frame = requestAnimationFrame(tick);
    } else {
      frame = 0;
      pulses.replaceChildren();
      sparks.length = 0;
      grain.setAttribute('seed', '3');
      for (const { dot } of neurons) dot.setAttribute('fill', '#fff');
      onComplete();
    }
  }

  return {
    restart() {
      elapsed = 0;
      previous = 0;
      nextSpark = 9000;
      pulses.replaceChildren();
      sparks.length = 0;
      for (const node of neurons) {
        node.flash = -1000;
        node.dot.setAttribute('fill', '#fff');
      }
      svg.classList.remove('is-drawing');
      void svg.getBoundingClientRect();
      svg.classList.add('is-drawing');
      if (running && !frame) frame = requestAnimationFrame(tick);
    },
    setPlaying(playing) {
      running = playing;
      svg.classList.toggle('is-playing', playing);
      if (playing && !frame && elapsed < 15800) frame = requestAnimationFrame(tick);
      if (!playing) {
        cancelAnimationFrame(frame);
        frame = 0;
        previous = 0;
      }
    },
    dispose() {
      cancelAnimationFrame(frame);
      svg.classList.remove('is-drawing', 'is-playing');
      for (const group of [base, washes, lines, labels, network, pulses]) group.replaceChildren();
    },
  };
}
