const DEFAULTS = {
  size: 240,
  depth: 1.0,
  speed: 2.0,
  duration: 2000,
  stagger: 100,
  pop: 1.15,
  restOpacity: 0.4,
  textSize: 1.2,
  tracking: 0,
  text: 'Generating',
  showText: true,
  highlightColor: '#ffffff',
  haloColor: '#a8eff2',
  coreColor: '#206781',
  haloColorAlt: '#ffca77',
  coreColorAlt: '#163a59',
  textColor: '#ffffff',
  playback: 'play',
};

function cssPx(value) {
  return typeof value === 'number' ? `${value}px` : String(value);
}

function cssTime(value) {
  return typeof value === 'number' ? `${value}ms` : String(value);
}

function buildLetters(text) {
  const frag = document.createDocumentFragment();
  Array.from(text).forEach((char, index) => {
    const span = document.createElement('span');
    span.className = 'gen-orb-letter';
    if (char === ' ') {
      span.classList.add('is-space');
      span.textContent = '\u00A0';
    } else {
      span.textContent = char;
    }
    span.style.setProperty('--i', String(index));
    frag.appendChild(span);
  });
  return frag;
}

/**
 * Mounts an Elevora-themed GeneratingOrb inside `container`.
 * Matches the CSS renderer parameters of GeneratingOrb while running
 * natively in vanilla DOM + GPU-composited CSS animations.
 */
export function mountGeneratingOrb(container, options = {}) {
  let config = { ...DEFAULTS, ...options };

  const root = document.createElement('div');
  root.className = 'gen-orb';
  root.setAttribute('role', 'img');
  root.setAttribute('aria-label', config.text || 'Generating');

  const aura = document.createElement('div');
  aura.className = 'gen-orb-aura';
  aura.setAttribute('aria-hidden', 'true');

  const ring = document.createElement('div');
  ring.className = 'gen-orb-ring';
  ring.setAttribute('aria-hidden', 'true');

  const spherePrimary = document.createElement('div');
  spherePrimary.className = 'gen-orb-sphere gen-orb-sphere--primary';
  spherePrimary.setAttribute('aria-hidden', 'true');

  const sphereAlt = document.createElement('div');
  sphereAlt.className = 'gen-orb-sphere gen-orb-sphere--alt';
  sphereAlt.setAttribute('aria-hidden', 'true');

  const rim = document.createElement('div');
  rim.className = 'gen-orb-rim';
  rim.setAttribute('aria-hidden', 'true');

  const label = document.createElement('div');
  label.className = 'gen-orb-text';
  label.setAttribute('aria-hidden', 'true');

  root.append(aura, ring, spherePrimary, sphereAlt, rim, label);
  container.replaceChildren(root);

  function applyConfig() {
    root.style.setProperty('--orb-size', cssPx(config.size));
    root.style.setProperty('--orb-depth', String(config.depth));
    root.style.setProperty('--orb-speed', String(Math.max(0.1, Number(config.speed) || 2)));
    root.style.setProperty('--orb-duration', cssTime(config.duration));
    root.style.setProperty('--orb-stagger', cssTime(config.stagger));
    root.style.setProperty('--orb-pop', String(config.pop));
    root.style.setProperty('--orb-rest-opacity', String(config.restOpacity));
    root.style.setProperty('--orb-text-size', String(config.textSize));
    root.style.setProperty('--orb-tracking', typeof config.tracking === 'number' ? `${config.tracking}em` : String(config.tracking));
    root.style.setProperty('--orb-highlight', config.highlightColor);
    root.style.setProperty('--orb-halo', config.haloColor);
    root.style.setProperty('--orb-core', config.coreColor);
    root.style.setProperty('--orb-halo-alt', config.haloColorAlt);
    root.style.setProperty('--orb-core-alt', config.coreColorAlt);
    root.style.setProperty('--orb-text-color', config.textColor);

    root.dataset.playback = config.playback === 'pause' ? 'pause' : 'play';
    root.setAttribute('aria-label', config.text || 'Generating');

    label.hidden = !config.showText;
    if (config.showText) {
      label.replaceChildren(buildLetters(config.text || ''));
    } else {
      label.replaceChildren();
    }
  }

  function setPhase(phase) {
    root.dataset.phase = phase;
  }

  function setText(nextText) {
    config = { ...config, text: nextText };
    root.setAttribute('aria-label', nextText || 'Generating');
    if (config.showText) {
      label.replaceChildren(buildLetters(nextText || ''));
    }
  }

  function setPlayback(playback) {
    config = { ...config, playback };
    root.dataset.playback = playback === 'pause' ? 'pause' : 'play';
  }

  function update(nextOptions = {}) {
    config = { ...config, ...nextOptions };
    applyConfig();
  }

  function destroy() {
    root.remove();
  }

  applyConfig();
  setPhase('idle');

  return {
    element: root,
    setPhase,
    setText,
    setPlayback,
    update,
    destroy,
  };
}
