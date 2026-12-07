import { useEffect } from 'react';
import { animate } from 'animejs';

export function useLandingMotion(pageRef, heroRef, canvasRef) {
  useEffect(() => {
    const page = pageRef.current;
    const hero = heroRef.current;
    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');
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
      let heroVisible = true;
      let frame = 0;
      let scrollFrame = 0;
      let lastPaint = 0;
      let width = 0;
      let height = 0;
      let pointerX = 0;
      let pointerY = 0;
      let lastScroll = window.scrollY;

      const particles = Array.from({ length: 56 }, (_, index) => ({
        x: (index * .6180339) % 1,
        y: ((index + 11) * .4142135) % 1,
        phase: index * 1.72,
        size: .45 + index % 4 * .24,
      }));

      function paint(time) {
        frame = 0;
        if (!heroVisible || document.hidden) return;

        const bounds = hero.getBoundingClientRect();
        const progress = Math.min(1, Math.max(0, -bounds.top / Math.max(bounds.height, 1)));
        hero.style.setProperty('--hero-flow', progress.toFixed(3));
        hero.style.setProperty('--scene-x', `${pointerX - progress * 26}px`);
        hero.style.setProperty('--scene-y', `${pointerY + progress * 38}px`);

        if (context && time - lastPaint > 48) {
          lastPaint = time;
          context.clearRect(0, 0, width, height);
          context.fillStyle = '#d8ffcb';
          for (const particle of particles) {
            context.globalAlpha = .22 + .16 * Math.sin(time * .0012 + particle.phase);
            const x = particle.x * width + Math.sin(time * .0003 + particle.phase) * 9;
            const y = particle.y * height - progress * 33;
            context.beginPath();
            context.arc(x, y, particle.size, 0, Math.PI * 2);
            context.fill();
          }
        }
        requestFrame();
      }

      function requestFrame() {
        if (!frame && heroVisible && !document.hidden) frame = requestAnimationFrame(paint);
      }

      function sizeScene() {
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        width = canvas.clientWidth;
        height = canvas.clientHeight;
        canvas.width = width * ratio;
        canvas.height = height * ratio;
        context?.setTransform(ratio, 0, 0, ratio, 0, 0);
        requestFrame();
      }

      const visibility = new IntersectionObserver(([entry]) => {
        heroVisible = entry.isIntersecting;
        requestFrame();
      });
      visibility.observe(hero);

      const images = Array.from(page.querySelectorAll('[data-image-motion]'));
      const visibleImages = new Set();
      const themeTransitions = page.querySelectorAll('[data-theme-transition]');
      const visibleTransitions = new Set();

      function paintScroll() {
        scrollFrame = 0;
        for (const image of visibleImages) {
          const { top, height } = image.getBoundingClientRect();
          const progress = Math.min(1, Math.max(0, (window.innerHeight - top) / (window.innerHeight + height)));
          image.style.setProperty('--image-progress', progress.toFixed(3));
        }
        for (const transition of visibleTransitions) {
          const { top, height } = transition.getBoundingClientRect();
          const progress = Math.min(1, Math.max(0, 1 - (top + height / 2) / window.innerHeight));
          transition.style.setProperty('--theme-edge', `${(34 + progress * 32).toFixed(2)}%`);
          transition.style.setProperty('--theme-glow', `${(12 + progress * 76).toFixed(2)}%`);
        }
      }

      function requestScrollFrame() {
        if (!scrollFrame && (visibleImages.size || visibleTransitions.size)) {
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
          const animation = entry.target.animate([
            { opacity: 0, transform: 'translateY(52px)', filter: 'blur(5px)' },
            { opacity: 1, transform: 'none', filter: 'none' },
          ], { duration: 950, easing: 'cubic-bezier(.18,.68,.25,1)' });
          animated.add(animation);
          animation.onfinish = () => animated.delete(animation);
          reveal.unobserve(entry.target);
        }
      }, { threshold: .16 });
      page.querySelectorAll('[data-reveal]').forEach((element) => reveal.observe(element));

      hero.addEventListener('pointermove', (event) => {
        if (event.pointerType !== 'mouse') return;
        const bounds = hero.getBoundingClientRect();
        pointerX = ((event.clientX - bounds.left) / bounds.width - .5) * 22;
        pointerY = ((event.clientY - bounds.top) / bounds.height - .5) * 14;
      }, { signal });
      hero.addEventListener('pointerleave', () => {
        pointerX = 0;
        pointerY = 0;
      }, { signal });
      window.addEventListener('resize', sizeScene, { signal });
      window.addEventListener('resize', requestScrollFrame, { signal });
      window.addEventListener('scroll', onScroll, { passive: true, signal });
      document.addEventListener('visibilitychange', requestFrame, { signal });

      sizeScene();
      stop = () => {
        controller.abort();
        visibility.disconnect();
        imageVisibility.disconnect();
        themeVisibility.disconnect();
        imageEntrance.disconnect();
        for (const image of revealImages) image.removeAttribute('data-anime-pending');
        for (const animation of imageReveals) animation.revert();
        for (const animation of imageWashes.values()) animation.revert();
        marqueeVisibility.disconnect();
        reveal.disconnect();
        marqueeAnimation.cancel();
        cancelAnimationFrame(frame);
        cancelAnimationFrame(scrollFrame);
        for (const transition of themeTransitions) {
          transition.style.removeProperty('--theme-edge');
          transition.style.removeProperty('--theme-glow');
        }
        for (const image of images) {
          image.removeAttribute('data-image-visible');
          image.style.removeProperty('--image-progress');
        }
        for (const animation of animated) animation.cancel();
        for (const label of decoding) label.removeAttribute('data-decoding');
        context?.clearRect(0, 0, width, height);
        for (const property of ['--scene-x', '--scene-y', '--hero-flow']) {
          hero.style.removeProperty(property);
        }
      };
    }

    setUpMotion();
    preference.addEventListener('change', setUpMotion);
    return () => {
      preference.removeEventListener('change', setUpMotion);
      stop();
    };
  }, [pageRef, heroRef, canvasRef]);
}
