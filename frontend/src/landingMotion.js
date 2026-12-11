import { useEffect } from 'react';
import { animate } from 'animejs';

export function useLandingMotion(pageRef) {
  useEffect(() => {
    const page = pageRef.current;
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    let stop = () => {};

    function setUpMotion() {
      stop();
      if (preference.matches) return;

      const controller = new AbortController();
      const { signal } = controller;
      const animated = new Set();
      const imageReveals = new Set();
      const imageWashes = new Map();
      const decoding = new Set();
      let scrollFrame = 0;
      let lastScroll = window.scrollY;

      const images = Array.from(page.querySelectorAll('[data-image-motion]'));
      const visibleImages = new Set();
      const themeTransitions = page.querySelectorAll('[data-theme-transition]');
      const visibleTransitions = new Set();
      const bridge = page.querySelector('[data-film-bridge]');
      const filmStart = bridge.querySelector('[data-film-start]');
      const filmEnd = bridge.querySelector('[data-film-end]');
      let filmInView = false;

      function paintFilm() {
        const { left, top, width } = bridge.getBoundingClientRect();
        const start = filmStart.getBoundingClientRect();
        const end = filmEnd.getBoundingClientRect();
        const fromY = start.top + start.height / 2;
        const toY = end.top + end.height / 2;
        const travel = Math.max(1, toY - fromY + window.innerHeight * .1);
        const progress = Math.min(1, Math.max(0, (window.innerHeight * .74 - fromY) / travel));
        const drift = Math.sin(progress * Math.PI);
        const fall = progress ** 1.36;
        const fromX = start.left + start.width / 2;
        const toX = end.left + end.width / 2;
        const x = fromX + (toX - fromX) * progress - width * .055 * drift - left;
        const y = fromY + (toY - fromY) * fall - 28 * drift - top;
        const arrival = Math.min(1, Math.max(0, (progress - .68) / .3));

        bridge.setAttribute('data-film-motion', '');
        bridge.style.setProperty('--film-x', `${x.toFixed(2)}px`);
        bridge.style.setProperty('--film-y', `${y.toFixed(2)}px`);
        bridge.style.setProperty('--film-angle', `${(-10 * (1 - progress) + 17 * drift).toFixed(2)}deg`);
        bridge.style.setProperty('--film-tilt', `${(-34 * drift).toFixed(2)}deg`);
        bridge.style.setProperty('--film-scale', (1 - .16 * progress + .1 * drift).toFixed(3));
        bridge.style.setProperty('--film-arrival', (arrival * arrival * (3 - 2 * arrival)).toFixed(3));
      }

      function paintScroll() {
        scrollFrame = 0;
        if (filmInView) paintFilm();
        for (const image of visibleImages) {
          const { top, height } = image.getBoundingClientRect();
          const progress = Math.min(1, Math.max(0, (window.innerHeight - top) / (window.innerHeight + height)));
          image.style.setProperty('--image-progress', progress.toFixed(3));
        }
        for (const transition of visibleTransitions) {
          const { top, height } = transition.getBoundingClientRect();
          const progress = Math.min(1, Math.max(0, 1 - (top + height / 2) / window.innerHeight));
          transition.style.setProperty('--theme-edge', `${(34 + progress * 32).toFixed(2)}%`);
        }
      }

      function requestScrollFrame() {
        if (!scrollFrame && (filmInView || visibleImages.size || visibleTransitions.size)) {
          scrollFrame = requestAnimationFrame(paintScroll);
        }
      }

      const imageVisibility = new IntersectionObserver((entries) => {
        for (const { target, isIntersecting } of entries) {
          target.toggleAttribute('data-image-visible', isIntersecting);
          if (isIntersecting) visibleImages.add(target);
          else visibleImages.delete(target);
        }
        requestScrollFrame();
      });
      images.forEach((image) => imageVisibility.observe(image));
      const themeVisibility = new IntersectionObserver((entries) => {
        for (const { target, isIntersecting } of entries) {
          if (isIntersecting) visibleTransitions.add(target);
          else visibleTransitions.delete(target);
        }
        requestScrollFrame();
      });
      themeTransitions.forEach((transition) => themeVisibility.observe(transition));
      const filmVisibility = new IntersectionObserver(([entry]) => {
        filmInView = entry.isIntersecting;
        requestScrollFrame();
      });
      filmVisibility.observe(bridge);

      const revealImages = page.querySelectorAll('[data-anime-image]');
      const enteredImages = new Set();
      const visibleRevealTargets = new Set();

      function playImageWash(target) {
        const existing = imageWashes.get(target);
        if (existing) {
          existing.restart();
          return;
        }
        imageWashes.set(target, animate(target.parentElement, {
          '--image-wash-x': ['-106%', '106%'],
          '--image-wash-opacity': [0, .95, 0],
          duration: target.dataset.animeImage === 'gallery' ? 1650 : 2400,
          ease: 'inOutSine',
        }));
      }

      const imageEntrance = new IntersectionObserver((entries) => {
        for (const { target, intersectionRatio } of entries) {
          if (intersectionRatio <= .12) visibleRevealTargets.delete(target);
          if (intersectionRatio < .34 || visibleRevealTargets.has(target)) continue;
          visibleRevealTargets.add(target);
          target.decode().then(() => {
            if (signal.aborted || !visibleRevealTargets.has(target)) return;
            if (!enteredImages.has(target)) {
              enteredImages.add(target);
              const gallery = target.dataset.animeImage === 'gallery';
              imageReveals.add(animate(target, {
                opacity: [gallery ? .35 : .16, 1],
                scale: [gallery ? 1.07 : 1.13, 1],
                clipPath: ['inset(8% 0% 22% 0%)', 'inset(0% 0% 0% 0%)'],
                filter: ['saturate(.48)', 'saturate(1)'],
                duration: gallery ? 680 : 1150,
                ease: 'outExpo',
              }));
              target.removeAttribute('data-anime-pending');
            }
            playImageWash(target);
          }, () => target.removeAttribute('data-anime-pending'));
        }
      }, { threshold: [.12, .34] });
      for (const image of revealImages) {
        image.setAttribute('data-anime-pending', '');
        imageEntrance.observe(image);
      }
      const marquee = page.querySelector('[data-marquee]');
      const belt = marquee.querySelector('.marquee-belt');
      const marqueeAnimation = belt.animate(
        [{ transform: 'translateX(0)' }, { transform: 'translateX(-50%)' }],
        { duration: 26000, iterations: Infinity },
      );
      marqueeAnimation.currentTime = 13000;
      marqueeAnimation.pause();
      const marqueeVisibility = new IntersectionObserver(([entry]) => {
        if (entry.isIntersecting) marqueeAnimation.play();
        else marqueeAnimation.pause();
      });
      marqueeVisibility.observe(marquee);

      function onScroll() {
        const nextScroll = window.scrollY;
        const direction = Math.sign(nextScroll - lastScroll);
        if (direction && marqueeAnimation.playbackRate !== direction) {
          marqueeAnimation.updatePlaybackRate(direction);
        }
        lastScroll = nextScroll;
        requestScrollFrame();
      }

      const reveal = new IntersectionObserver((entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          for (const label of entry.target.querySelectorAll('[data-decode]')) {
            label.setAttribute('data-decoding', '');
            decoding.add(label);
          }
          const panel = entry.target.dataset.reveal === 'panel';
          const keyframes = panel
            ? [{ clipPath: 'inset(0 0 100% 0)' }, { clipPath: 'inset(0)' }]
            : [
              { opacity: 0, transform: 'translateY(52px)', filter: 'blur(5px)' },
              { opacity: 1, transform: 'none', filter: 'none' },
            ];
          const animation = entry.target.animate(keyframes, {
            duration: panel ? 720 : 950,
            easing: 'cubic-bezier(.18,.68,.25,1)',
          });
          animated.add(animation);
          animation.onfinish = () => animated.delete(animation);
          reveal.unobserve(entry.target);
        }
      }, { threshold: .16 });
      page.querySelectorAll('[data-reveal]').forEach((element) => reveal.observe(element));

      window.addEventListener('resize', requestScrollFrame, { signal });
      window.addEventListener('scroll', onScroll, { passive: true, signal });

      stop = () => {
        controller.abort();
        imageVisibility.disconnect();
        themeVisibility.disconnect();
        filmVisibility.disconnect();
        bridge.removeAttribute('data-film-motion');
        for (const property of ['x', 'y', 'angle', 'tilt', 'scale', 'arrival']) {
          bridge.style.removeProperty(`--film-${property}`);
        }
        imageEntrance.disconnect();
        for (const image of revealImages) image.removeAttribute('data-anime-pending');
        for (const animation of imageReveals) animation.revert();
        for (const animation of imageWashes.values()) animation.revert();
        marqueeVisibility.disconnect();
        reveal.disconnect();
        marqueeAnimation.cancel();
        cancelAnimationFrame(scrollFrame);
        for (const transition of themeTransitions) {
          transition.style.removeProperty('--theme-edge');
        }
        for (const image of images) {
          image.removeAttribute('data-image-visible');
          image.style.removeProperty('--image-progress');
        }
        for (const animation of animated) animation.cancel();
        for (const label of decoding) label.removeAttribute('data-decoding');
      };
    }

    setUpMotion();
    preference.addEventListener('change', setUpMotion);
    return () => {
      preference.removeEventListener('change', setUpMotion);
      stop();
    };
  }, [pageRef]);
}
