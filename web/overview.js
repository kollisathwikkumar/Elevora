const exhibit = document.querySelector('.ov-exhibit');
const map = exhibit.querySelector('.ov-map');
const leftSelect = exhibit.querySelector('#worked-left');
const layerRadios = [...exhibit.querySelectorAll('input[name="worked-layer"]')];
const leftLabel = exhibit.querySelector('#worked-left-label');
const rightLabel = exhibit.querySelector('#worked-right-label');
const leftImage = exhibit.querySelector('#worked-left-image');
const rightImage = exhibit.querySelector('#worked-right-image');
const layers = {
  aerial: ['Aerial', 'Image only', 'Squares A and B mark the same two 3.2 m sample areas in the photograph.'],
  reconstruction: ['Reconstruction', '5.44 m', 'Reconstructed height difference between the two 3.2 m squares.'],
  alternative: ['Alternative', '2.00 m', 'Height difference after fitting the capped surface to the same 196 footprint means.'],
  reference: ['Reference', '2.89 m', 'Height difference between the same two squares in the reference DSM.'],
};

let left = leftSelect.value;
let right = layerRadios.find(input => input.checked).value;
let split = 48;
let activePointer = null;

// DOM adaptation of Dice UI Compare Slider by Sadman Sakib (MIT).
// Source: https://21st.dev/@diceui/components/compare-slider
// Notice: web/vendor/dice-ui-LICENSE.txt
function setDivider(value) {
  split = Math.round(Math.max(0, Math.min(100, value)));
  map.style.setProperty('--ov-position', split + '%');
  map.setAttribute('aria-valuenow', String(split));
  map.setAttribute('aria-valuetext', split + '% ' + layers[left][0] + ', ' + (100 - split) + '% ' + layers[right][0]);
}

function pointerPosition(event) {
  const bounds = map.getBoundingClientRect();
  if (bounds.width) setDivider(100 * (event.clientX - bounds.left) / bounds.width);
}

map.addEventListener('pointerdown', event => {
  if (!event.isPrimary || event.button !== 0) return;
  activePointer = event.pointerId;
  map.setPointerCapture(activePointer);
  map.focus({preventScroll:true});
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

function showLayers() {
  leftSelect.value = left;
  layerRadios.find(input => input.value === right).checked = true;
  leftImage.src = '/web/assets/overview/' + left + '.webp';
  rightImage.src = '/web/assets/overview/' + right + '.webp';
  leftLabel.textContent = 'Left / ' + layers[left][0];
  rightLabel.textContent = 'Right / ' + layers[right][0];
  exhibit.querySelector('#worked-value').textContent = layers[right][1];
  exhibit.querySelector('#worked-description').textContent = layers[right][2];
  setDivider(split);
}
leftSelect.addEventListener('change', () => {
  if (leftSelect.value === right) right = left;
  left = leftSelect.value;
  showLayers();
});
for (const input of layerRadios) {
  input.addEventListener('change', () => {
    if (input.value === left) left = right;
    right = input.value;
    showLayers();
  });
}
showLayers();

function scrollToSection(target) {
  target.scrollIntoView({block:'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});
}

document.querySelector('#hero-method').addEventListener('click', () => {
  const title = document.querySelector('#worked-title');
  title.tabIndex = -1;
  title.focus({preventScroll:true});
  scrollToSection(document.querySelector('.ov-method'));
});

document.querySelector('#footer-top').addEventListener('click', event => {
  event.preventDefault();
  const title = document.querySelector('#landing-title');
  title.tabIndex = -1;
  title.focus({preventScroll:true});
  window.scrollTo({top:0, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});
});
