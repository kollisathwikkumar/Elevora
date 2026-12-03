/**
 * Mounts an animated wave-bar footer into `footerEl` (adapted from AnimatedFooter
 * to Elevora's vanilla ES module architecture).
 */
export function mountAnimatedFooter(footerEl, options = {}) {
  const barCount = options.barCount ?? 23;
  const waveHost = footerEl.querySelector('#waveBars');
  const backToTop = footerEl.querySelector('#footer-top');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  const bars = [];
  if (waveHost) {
    const frag = document.createDocumentFragment();
    for (let i = 0; i < barCount; i++) {
      const bar = document.createElement('div');
      bar.className = 'wave-segment';
      bar.style.height = `${i + 1}px`;
      bar.style.marginTop = '-2px';
      frag.appendChild(bar);
      bars.push(bar);
    }
    waveHost.replaceChildren(frag);
  }

  let isVisible = false;
  let rafId = 0;
  let t = 0;
  let lastTime = 0;

  function renderFrame(phase) {
    let offset = 0;
    for (let i = 0; i < bars.length; i++) {
      offset += Math.max(0, 20 * Math.sin((phase + i) * 0.3));
      bars[i].style.transform = `translate3d(0, ${(i + offset).toFixed(2)}px, 0)`;
    }
  }

  function tick(now) {
    if (!isVisible || footerEl.hidden || reducedMotion.matches) {
      rafId = 0;
      return;
    }
    const dt = lastTime ? Math.min((now - lastTime) / 1000, 0.05) : 1 / 60;
    lastTime = now;
    renderFrame(t);
    t += dt * 6; // Matches 0.1 rad/step at 60fps consistently across refresh rates
    rafId = requestAnimationFrame(tick);
  }

  function syncAnimation() {
    const shouldRun = isVisible && !footerEl.hidden && !reducedMotion.matches && bars.length > 0;
    if (shouldRun && !rafId) {
      lastTime = 0;
      rafId = requestAnimationFrame(tick);
    } else if (!shouldRun && rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  renderFrame(0);

  const observer = new IntersectionObserver(
    (entries) => {
      const [entry] = entries;
      isVisible = Boolean(entry?.isIntersecting);
      syncAnimation();
    },
    { threshold: 0.15 }
  );
  observer.observe(footerEl);

  const onReducedMotionChange = () => {
    if (reducedMotion.matches) renderFrame(0);
    syncAnimation();
  };
  reducedMotion.addEventListener?.('change', onReducedMotionChange);

  backToTop?.addEventListener('click', () => {
    window.scrollTo({
      top: 0,
      behavior: reducedMotion.matches ? 'auto' : 'smooth',
    });
  });

  return {
    sync: syncAnimation,
    destroy() {
      observer.disconnect();
      if (rafId) cancelAnimationFrame(rafId);
      reducedMotion.removeEventListener?.('change', onReducedMotionChange);
    },
  };
}
