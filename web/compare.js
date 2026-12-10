/** Accept a stationary touch even on platforms that omit the compatibility click. */
export function onMapTap(map, sample) {
  let touch = null;
  let lastTap = null;
  map.addEventListener('pointerdown', event => {
    if (event.pointerType === 'touch') {
      touch = event.isPrimary ? {id: event.pointerId, x: event.clientX, y: event.clientY} : null;
    }
  });
  map.addEventListener('pointermove', event => {
    if (touch?.id === event.pointerId && Math.hypot(event.clientX - touch.x, event.clientY - touch.y) > 8) touch = null;
  });
  map.addEventListener('pointercancel', () => { touch = null; });
  map.addEventListener('pointerup', event => {
    if (touch?.id !== event.pointerId) return;
    touch = null;
    lastTap = {x: event.clientX, y: event.clientY, time: event.timeStamp};
    sample(event);
  });
  map.addEventListener('click', event => {
    // Older browsers report a MouseEvent after touch. Match its location when the source is unknown.
    if (event.pointerType === 'touch' || event.sourceCapabilities?.firesTouchEvents ||
        (!event.pointerType && event.detail && lastTap && event.timeStamp - lastTap.time < 700 &&
         Math.hypot(event.clientX - lastTap.x, event.clientY - lastTap.y) < 8)) return;
    sample(event);
  });
}

/** Control the shared divider. The original map elements handle all image sampling. */
export function mountComparison(maps, controls, track) {
  const handle = track.querySelector('[role="slider"]');
  const buttons = [...controls.querySelectorAll('[data-compare-layout]')];
  let layout = 'side';
  let position = 50;
  let drag = null;

  function setPosition(value) {
    position = Math.max(0, Math.min(100, Math.round(value)));
    maps.style.setProperty('--wipe-position', position + '%');
    handle.setAttribute('aria-valuenow', position);
    handle.setAttribute('aria-valuetext', position + ' percent left surface');
  }

  function update(isComparing, ratio) {
    controls.hidden = !isComparing;
    const swipe = isComparing && layout === 'swipe';
    maps.classList.toggle('is-wipe', swipe);
    track.hidden = !swipe;
    if (ratio > 0 && Number.isFinite(ratio)) maps.style.setProperty('--map-ratio', ratio);
    buttons.forEach(button => button.setAttribute('aria-pressed', button.dataset.compareLayout === layout));
  }

  for (const button of buttons) {
    button.addEventListener('click', () => {
      layout = button.dataset.compareLayout;
      update(true);
    });
  }

  handle.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    drag = {id: event.pointerId, x: event.clientX, position};
    handle.setPointerCapture(event.pointerId);
    handle.focus({preventScroll: true});
    event.preventDefault();
  });
  handle.addEventListener('pointermove', event => {
    if (event.pointerId !== drag?.id) return;
    const width = track.getBoundingClientRect().width;
    if (width) setPosition(drag.position + 100 * (event.clientX - drag.x) / width);
  });
  handle.addEventListener('lostpointercapture', () => { drag = null; });
  handle.addEventListener('keydown', event => {
    const step = event.shiftKey ? 10 : 1;
    const positions = {
      ArrowLeft: position - step, ArrowRight: position + step,
      ArrowDown: position - step, ArrowUp: position + step,
      PageDown: position - 10, PageUp: position + 10, Home: 0, End: 100
    };
    if (!Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    setPosition(positions[event.key]);
  });
  return {update, get swiping() { return !track.hidden; }};
}
