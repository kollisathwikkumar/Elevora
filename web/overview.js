const exhibit = document.querySelector('.ov-exhibit');
const map = exhibit?.querySelector('.ov-map');
const leftSelect = document.querySelector('#worked-left');
const layerRadios = [...document.querySelectorAll('input[name="worked-layer"]')];
const leftLabel = exhibit?.querySelector('#worked-left-label');
const rightLabel = exhibit?.querySelector('#worked-right-label');
const leftImage = exhibit?.querySelector('#worked-left-image');
const rightImage = exhibit?.querySelector('#worked-right-image');
const contrastValue = document.querySelector('#worked-value');
const contrastDescription = document.querySelector('#worked-description');
const auditSteps = [...document.querySelectorAll('.ev-audit-step[data-audit-layer]')];

const layers = {
  aerial: ['Aerial', 'Image only', 'Squares A and B mark the same two 3.2 m sample areas in the photograph.'],
  reconstruction: ['Reconstruction', '5.44 m', 'Reconstructed height difference between the two 3.2 m squares.'],
  alternative: ['Alternative', '2.00 m', 'Height difference after fitting the capped surface to the same 196 footprint means.'],
  reference: ['Reference', '2.89 m', 'Height difference between the same two squares in the reference DSM.'],
};

let left = leftSelect ? leftSelect.value : 'aerial';
let right = layerRadios.find(input => input.checked)?.value || 'reconstruction';
let split = 48;
let activePointer = null;

// DOM adaptation of Dice UI Compare Slider by Sadman Sakib (MIT).
// Notice: web/vendor/dice-ui-LICENSE.txt
function setDivider(value) {
  if (!map) return;
  split = Math.round(Math.max(0, Math.min(100, value)));
  map.style.setProperty('--ov-position', split + '%');
  map.setAttribute('aria-valuenow', String(split));
  map.setAttribute('aria-valuetext', split + '% ' + layers[left][0] + ', ' + (100 - split) + '% ' + layers[right][0]);
}

function pointerPosition(event) {
  const bounds = map.getBoundingClientRect();
  if (bounds.width) setDivider(100 * (event.clientX - bounds.left) / bounds.width);
}

if (map) {
  map.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    activePointer = event.pointerId;
    map.setPointerCapture(activePointer);
    map.focus({preventScroll: true});
    pointerPosition(event);
  });
  map.addEventListener('pointermove', event => {
    if (event.pointerId === activePointer) pointerPosition(event);
  });
  map.addEventListener('lostpointercapture', () => { activePointer = null; });
  map.addEventListener('keydown', event => {
    const step = event.shiftKey ? 10 : 1;
    switch (event.key) {
      case 'Home': setDivider(0); break;
      case 'End': setDivider(100); break;
      case 'PageDown': setDivider(split + 10); break;
      case 'PageUp': setDivider(split - 10); break;
      case 'ArrowRight': setDivider(split + step); break;
      case 'ArrowLeft': setDivider(split - step); break;
      default: return;
    }
    event.preventDefault();
  });
}

function syncAuditSteps() {
  for (const step of auditSteps) {
    const matched = step.dataset.auditLayer === right;
    step.classList.toggle('is-matched', matched);
    step.querySelector('button')?.setAttribute('aria-pressed', String(matched));
  }
}

function showLayers(animateReadout = false) {
  if (!map || !leftSelect || !leftImage || !rightImage) return;
  leftSelect.value = left;
  const activeRadio = layerRadios.find(input => input.value === right);
  if (activeRadio) activeRadio.checked = true;
  leftImage.src = '/web/assets/overview/' + left + '.webp';
  rightImage.src = '/web/assets/overview/' + right + '.webp';
  if (leftLabel) leftLabel.textContent = 'Left / ' + layers[left][0];
  if (rightLabel) rightLabel.textContent = 'Right / ' + layers[right][0];
  if (contrastValue) contrastValue.textContent = layers[right][1];
  if (contrastDescription) contrastDescription.textContent = layers[right][2];
  syncAuditSteps();
  setDivider(split);

  if (animateReadout && contrastValue && window.gsap && !reducedMotion.matches) {
    window.gsap.fromTo(
      [contrastValue, contrastDescription],
      {y: 8, opacity: 0.4},
      {y: 0, opacity: 1, duration: 0.36, stagger: 0.04, ease: 'power3.out', clearProps: 'transform,opacity'}
    );
  }
}

leftSelect?.addEventListener('change', () => {
  if (leftSelect.value === right) right = left;
  left = leftSelect.value;
  showLayers(false);
});

for (const input of layerRadios) {
  input.addEventListener('change', () => {
    if (input.value === left) left = right;
    right = input.value;
    showLayers(true);
  });
}

for (const step of auditSteps) {
  step.querySelector('button')?.addEventListener('click', () => {
    const target = step.dataset.auditLayer;
    if (!target || target === right) return;
    if (target === left) left = right;
    right = target;
    showLayers(true);
  });
}

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
showLayers(false);

/* ---- Smooth Editorial Scroll-to-Reveal Choreography ---- */
const revealEls = [...document.querySelectorAll('#overview-compare [data-reveal]')];
const revealLines = [...document.querySelectorAll('#overview-compare [data-reveal-line]')];

function revealElement(el, delay = 0) {
  if (el.dataset.revealed) return;
  el.dataset.revealed = '1';
  if (window.gsap && !reducedMotion.matches) {
    const done = () => {
      el.classList.add('is-in');
      window.gsap.set(el, {clearProps: 'transform,opacity,clipPath'});
    };
    if (el.hasAttribute('data-reveal-line')) {
      window.gsap.fromTo(
        el,
        {scaleX: 0},
        {scaleX: 1, duration: 0.85, delay, ease: 'power3.out', onComplete: done}
      );
    } else {
      window.gsap.fromTo(
        el,
        {y: 26, opacity: 0, clipPath: 'inset(0 0 14% 0)'},
        {y: 0, opacity: 1, clipPath: 'inset(0 0 0% 0)', duration: 0.72, delay, ease: 'power3.out', onComplete: done}
      );
    }
  } else {
    el.classList.add('is-in');
  }
}

function revealVisibleNow() {
  const vh = window.innerHeight || 900;
  let stagger = 0;
  for (const el of [...revealLines, ...revealEls]) {
    if (el.dataset.revealed) continue;
    const rect = el.getBoundingClientRect();
    if (rect.top <= vh * 0.94 && rect.bottom >= 0) {
      revealElement(el, Math.min(0.32, stagger * 0.06));
      stagger++;
    }
  }
}

if (!reducedMotion.matches && 'IntersectionObserver' in window) {
  document.documentElement.classList.add('has-reveal');
  if (window.gsap) document.documentElement.classList.add('has-gsap');
  const io = new IntersectionObserver(entries => {
    let idx = 0;
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      revealElement(entry.target, Math.min(0.28, idx * 0.07));
      io.unobserve(entry.target);
      idx++;
    }
  }, {threshold: 0.14, rootMargin: '0px 0px -6% 0px'});

  for (const el of [...revealLines, ...revealEls]) io.observe(el);
  revealVisibleNow();
} else {
  for (const el of [...revealLines, ...revealEls]) el.classList.add('is-in');
}

/* ---- Ambient background video playback & visibility sync ---- */
const heroPage = document.querySelector('#hero');
const videoSyncers = [];

function bindAmbientVideo(container, video, extraGate) {
  if (!container || !video) return;
  let inView = true;
  function sync() {
    const gateOk = extraGate ? !extraGate.hidden : !container.hidden;
    const visible = inView && gateOk && !document.hidden && !reducedMotion.matches;
    if (visible) {
      if (video.paused) video.play().catch(() => {});
    } else if (!video.paused) {
      video.pause();
    }
  }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(entries => {
      inView = entries.some(entry => entry.isIntersecting);
      sync();
    }, {threshold: 0.05}).observe(container);
  }
  for (const target of [container, extraGate]) {
    if (target && 'MutationObserver' in window) {
      new MutationObserver(sync).observe(target, {attributes: true, attributeFilter: ['hidden']});
    }
  }
  document.addEventListener('visibilitychange', sync);
  reducedMotion.addEventListener('change', sync);
  videoSyncers.push(sync);
  sync();
}

bindAmbientVideo(document.querySelector('.hud-hero'), document.querySelector('#hero-video'), heroPage);
bindAmbientVideo(document.querySelector('#landing-footer'), document.querySelector('#footer-earth-video'));

/* ---- Topbar scroll state on landing ---- */
function syncTopbar() {
  const onLanding = document.body.dataset.page === 'landing';
  document.body.classList.toggle('is-scrolled', onLanding && window.scrollY > 80);
}
window.addEventListener('scroll', syncTopbar, {passive: true});
window.addEventListener('elevora:overview-shown', () => {
  syncTopbar();
  for (const sync of videoSyncers) sync();
  revealVisibleNow();
});
syncTopbar();

/* ---- Footer back-to-top ---- */
document.querySelector('#footer-top')?.addEventListener('click', event => {
  event.preventDefault();
  const title = document.querySelector('#landing-title');
  if (title) {
    title.tabIndex = -1;
    title.focus({preventScroll: true});
  }
  window.scrollTo({top: 0, behavior: reducedMotion.matches ? 'instant' : 'smooth'});
});
