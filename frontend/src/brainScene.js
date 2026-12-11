import {
  Color, IcosahedronGeometry, Mesh, MeshBasicMaterial, MeshNormalMaterial, OrthographicCamera,
  PerspectiveCamera, PlaneGeometry, RingGeometry, Scene, ShaderMaterial, Spherical, Vector2, Vector3,
  WebGLRenderer, WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export async function createBrainScene(host, labelLayer, regions, signal) {
  const response = await fetch('/models/reference-brain.glb', { signal });
  if (!response.ok) throw new Error(`Brain model request failed with status ${response.status}.`);
  const { scene: anatomy } = await new GLTFLoader().parseAsync(await response.arrayBuffer(), '');
  if (signal.aborted) return null;
  const renderer = new WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.domElement.setAttribute('aria-hidden', 'true');
  host.append(renderer.domElement);

  const scene = new Scene();
  const markersScene = new Scene();
  const camera = new PerspectiveCamera(34, 1, .1, 60);
  const view = camera.clone();
  const initialPosition = new Vector3(6.7, 1.85, -3.45);
  camera.position.copy(initialPosition);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, -.12, 0);
  controls.enablePan = false;
  controls.enableZoom = false;
  controls.enableDamping = true;
  controls.dampingFactor = .075;
  controls.autoRotateSpeed = .7;
  controls.maxPolarAngle = Math.PI * .85;
  controls.minPolarAngle = Math.PI * .16;
  controls.update();
  controls.saveState();

  scene.add(anatomy);

  const originalMaterials = new Set();
  const normals = new MeshNormalMaterial();
  const left = anatomy.getObjectByName('Cortex_L');
  const right = anatomy.getObjectByName('Cortex_R');
  const rear = [anatomy.getObjectByName('Cerebellum_L'), anatomy.getObjectByName('Cerebellum_R')];
  const stem = anatomy.getObjectByName('BrainStem');
  for (const part of [left, right, ...rear, stem]) {
    originalMaterials.add(part.material);
    part.material = normals;
  }
  for (const material of originalMaterials) material.dispose();

  // Trace silhouettes and cortical folds from the rendered surface normals.
  const normalTarget = new WebGLRenderTarget(1, 1);
  const paper = new Scene();
  const paperCamera = new OrthographicCamera();
  const drawing = new Mesh(new PlaneGeometry(2, 2), new ShaderMaterial({
    uniforms: {
      normals: { value: normalTarget.texture },
      stepSize: { value: new Vector2() },
    },
    vertexShader: `
      varying vec2 sampleUv;
      void main() {
        sampleUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D normals;
      uniform vec2 stepSize;
      varying vec2 sampleUv;
      void main() {
        vec4 center = texture2D(normals, sampleUv);
        if (center.a < 0.5) discard;
        vec4 left = texture2D(normals, sampleUv - vec2(stepSize.x, 0.0));
        vec4 right = texture2D(normals, sampleUv + vec2(stepSize.x, 0.0));
        vec4 down = texture2D(normals, sampleUv - vec2(0.0, stepSize.y));
        vec4 up = texture2D(normals, sampleUv + vec2(0.0, stepSize.y));
        float edge = max(length(left - right), length(down - up));
        float contour = smoothstep(.09, .38, edge);
        vec3 normal = center.rgb * 2.0 - 1.0;
        float shade = 1.0 - smoothstep(-.4, .7, dot(normal, normalize(vec3(-.4, .65, .8))));
        float hatch = smoothstep(.62, .94, sin((gl_FragCoord.x + gl_FragCoord.y * .8) * 1.05));
        float density = .045 + shade * (.14 + hatch * .14) + contour * .74;
        vec3 ink = mix(vec3(.96, .955, .94), vec3(.22, .24, .23), clamp(density, 0.0, 1.0));
        gl_FragColor = vec4(ink, 1.0);
      }
    `,
  }));
  drawing.frustumCulled = false;
  paper.add(drawing);

  const pointShape = new IcosahedronGeometry(.095, 2);
  const ringShape = new RingGeometry(.139, .153, 48);
  const labels = Array.from(labelLayer.querySelectorAll('[data-brain-region]'));
  const markers = regions.map((region, index) => {
    const tint = new Color(region.color);
    const regionSurface = new MeshBasicMaterial({ color: tint, transparent: true, opacity: .76, depthTest: false, depthWrite: false });
    const ringInk = new MeshBasicMaterial({ color: tint, transparent: true, depthTest: false, depthWrite: false });
    const point = new Mesh(pointShape, regionSurface);
    const ring = new Mesh(ringShape, ringInk);
    point.renderOrder = 2;
    ring.renderOrder = 3;
    markersScene.add(point, ring);
    return { point, ring, label: labels[index], position: new Vector3(...region.position) };
  });

  const screen = new Vector3();
  let settings = { selected: 0, separated: false, rotating: false, reduced: false };
  let separation = 0;
  const angle = new Spherical();
  let progress = 0;
  let pose = 0;
  const emphasis = regions.map((_, index) => index === 0 ? 1 : 0);
  let frame = 0;
  let previous = 0;
  let visible = true;

  function paint(time) {
    frame = 0;
    if (!visible || document.hidden) return;
    const elapsed = previous ? Math.min(50, time - previous) : 16;
    previous = time;
    const easing = settings.reduced ? 1 : 1 - Math.exp(-elapsed / 145);
    pose += ((settings.reduced ? 0 : progress) - pose) * easing;
    const spread = Math.sin(Math.PI * pose) * .8;
    separation += ((settings.separated ? 1 : spread) - separation) * easing;
    left.position.x = -.55 * separation;
    right.position.x = .55 * separation;
    for (const part of rear) part.position.y = -.28 * separation;
    stem.position.y = -.38 * separation;
    controls.autoRotate = settings.rotating && !settings.reduced;
    controls.enableDamping = !settings.reduced;
    controls.update(elapsed / 1000);
    angle.setFromVector3(view.position.copy(camera.position).sub(controls.target));
    angle.theta -= 2.2 * pose;
    angle.phi += .36 * pose - .28 * spread;
    angle.makeSafe();
    view.position.setFromSpherical(angle).add(controls.target);
    view.lookAt(controls.target);
    view.updateMatrixWorld();

    for (const [index, { point, ring, label, position }] of markers.entries()) {
      emphasis[index] += ((settings.selected === index ? 1 : 0) - emphasis[index]) * easing;
      const focus = emphasis[index];
      point.position.copy(position);
      point.position.x += Math.sign(position.x) * .55 * separation;
      point.position.y -= position.x === 0 ? .15 * separation : 0;
      point.material.opacity = .84 * focus;
      point.scale.setScalar(.49 + .67 * focus);
      ring.position.copy(point.position);
      ring.quaternion.copy(view.quaternion);
      const pulse = settings.reduced ? 0 : Math.sin(time / 280) * .13;
      ring.scale.setScalar(.72 + (.58 + pulse) * focus);
      ring.material.opacity = .72 * focus;

      screen.copy(point.position).project(view);
      const x = Math.min(.92, Math.max(.08, (screen.x + 1) / 2));
      const y = Math.min(.9, Math.max(.1, (1 - screen.y) / 2));
      label.style.left = `${x * 100}%`;
      label.style.top = `${y * 100}%`;
      const side = x > .61 ? 'left' : 'right';
      if (label.dataset.labelSide !== side) label.dataset.labelSide = side;
    }
    renderer.setRenderTarget(normalTarget);
    renderer.render(scene, view);
    renderer.setRenderTarget(null);
    renderer.render(paper, paperCamera);
    renderer.autoClear = false;
    renderer.render(markersScene, view);
    renderer.autoClear = true;
    if (!settings.reduced) requestPaint();
  }

  function requestPaint() {
    if (visible && !document.hidden && !frame) frame = requestAnimationFrame(paint);
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = host;
    camera.aspect = width / Math.max(1, height);
    camera.fov = camera.aspect < 1 ? 44 : 31;
    camera.updateProjectionMatrix();
    view.aspect = camera.aspect;
    view.fov = camera.fov;
    view.updateProjectionMatrix();
    renderer.setSize(width, height);
    const size = renderer.getDrawingBufferSize(drawing.material.uniforms.stepSize.value);
    normalTarget.setSize(Math.max(1, size.x), Math.max(1, size.y));
    size.set(1.45 / Math.max(1, size.x), 1.45 / Math.max(1, size.y));
    requestPaint();
  }

  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    requestPaint();
  });
  const resizer = new ResizeObserver(resize);
  observer.observe(host);
  resizer.observe(host);
  document.addEventListener('visibilitychange', requestPaint);
  controls.addEventListener('change', requestPaint);
  resize();

  return {
    update(next) { settings = next; requestPaint(); },
    setProgress(next) { progress = next; requestPaint(); },
    reset() { controls.reset(); requestPaint(); },
    rotate(delta) {
      const angle = new Spherical().setFromVector3(camera.position.clone().sub(controls.target));
      angle.theta += delta;
      camera.position.setFromSpherical(angle).add(controls.target);
      controls.update();
      requestPaint();
    },
    dispose() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      resizer.disconnect();
      document.removeEventListener('visibilitychange', requestPaint);
      controls.removeEventListener('change', requestPaint);
      controls.dispose();
      const resources = new Set();
      for (const layer of [scene, markersScene, paper]) {
        layer.traverse((object) => {
          if (object.geometry) resources.add(object.geometry);
          if (object.material) resources.add(object.material);
        });
      }
      for (const resource of resources) resource.dispose();
      normalTarget.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
