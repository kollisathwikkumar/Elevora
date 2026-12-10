// Native DOM adaptation of SmoothUI Animated Tabs by Eduardo Calvo.
// The MIT license is in vendor/smoothui-LICENSE.txt.
const selection = 'button[aria-current="page"],button[aria-selected="true"],button[aria-pressed="true"]';

function mountIndicator(list) {
  const line = document.createElement('span');
  line.className = 'atlas-tab-line';
  line.setAttribute('aria-hidden', 'true');
  list.append(line);
  list.classList.add('atlas-indicator-list');

  function measure() {
    const active = list.querySelector(selection);
    if (!active?.offsetWidth) {
      line.hidden = true;
      line.classList.remove('has-position');
      return;
    }
    const target = 'translate(' + active.offsetLeft + 'px,' +
      (active.offsetTop + active.offsetHeight - 2) + 'px) scaleX(' + active.offsetWidth + ')';
    if (line.style.transform === target && !line.hidden) return;
    if (line.style.transform && !line.hidden) line.classList.add('has-position');
    line.style.transform = target;
    line.hidden = false;
  }
  const size = new ResizeObserver(measure);
  size.observe(list);
  list.querySelectorAll('button').forEach(button => size.observe(button));
  new MutationObserver(measure).observe(list, {
    subtree:true, attributes:true, attributeFilter:['aria-current','aria-selected','aria-pressed']
  });
  measure();
}

const menu = document.getElementById('site-menu');
const nav = document.getElementById('topbar');
const links = document.getElementById('section-navigation');
export function closeSiteMenu() {
  menu.setAttribute('aria-expanded', 'false');
}
menu.addEventListener('click', () => {
  menu.setAttribute('aria-expanded', String(menu.getAttribute('aria-expanded') !== 'true'));
});
nav.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
    closeSiteMenu();
    menu.focus();
  }
});
document.addEventListener('pointerdown', event => { if (!nav.contains(event.target)) closeSiteMenu(); });
nav.addEventListener('focusout', event => { if (!nav.contains(event.relatedTarget)) closeSiteMenu(); });
matchMedia('(max-width: 620px)').addEventListener('change', closeSiteMenu);
for (const list of [links, document.querySelector('.studio-modes'), document.querySelector('.console-tabs')]) {
  if (list) mountIndicator(list);
}
