const card = document.querySelector('.study-accuracy');

async function openChart() {
  const {Chart} = await import('./vendor/chart-bars.min.js');
  const table = card.querySelector('#accuracy-table');
  const cohorts = Array.from(table.tHead.rows[0].cells).slice(1).map(cell => cell.textContent.trim());
  const methods = Array.from(table.tBodies[0].rows, row => ({
    name: row.cells[0].textContent.trim(),
    values: Array.from(row.cells).slice(1).map(cell => Number(cell.textContent))
  }));
  const explorer = card.querySelector('#accuracy-explorer');
  const fields = explorer.querySelector('.cohort-selector');
  const canvas = explorer.querySelector('canvas');
  const lowest = explorer.querySelector('#accuracy-lowest');
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const style = getComputedStyle(card);
  const font = style.fontFamily;
  const highlight = style.getPropertyValue('--study-accent').trim();
  const fill = style.getPropertyValue('--study-bar').trim();
  const limit = Math.ceil(Math.max(...methods.flatMap(method => method.values)));

  cohorts.forEach((cohort, index) => {
    const label = document.createElement('label');
    const radio = document.createElement('input');
    const name = document.createElement('span');
    radio.type = 'radio';
    radio.name = 'accuracy-cohort';
    radio.value = String(index);
    radio.checked = index === 0;
    name.textContent = cohort;
    label.append(radio, name);
    fields.append(label);
  });

  explorer.hidden = false;
  const axisColour = style.getPropertyValue('--study-muted').trim();
  const chart = new Chart(canvas, {
    type: 'bar',
    data: {
      labels: methods.map(method => method.name.split(' · ')),
      datasets: [{
        label: 'Mean absolute error',
        data: [],
        borderRadius: 0,
        barThickness: 12
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      layout: {padding: {right: 32}},
      plugins: {
        tooltip: {
          displayColors: false,
          titleFont: {family: font},
          bodyFont: {family: font},
          callbacks: {
            title: entries => methods[entries[0].dataIndex].name,
            label: item => `${item.parsed.x.toFixed(3)} m`
          }
        }
      },
      scales: {
        x: {
          min: 0, max: limit,
          grid: {color: style.getPropertyValue('--study-edge').trim(), drawTicks: false},
          border: {display: false},
          ticks: {stepSize: 1, color: axisColour, font: {family: 'monospace', size: 11}, padding: 8}
        },
        y: {
          grid: {display: false},
          border: {display: false},
          ticks: {color: style.getPropertyValue('--study-ink').trim(), font: {family: font, size: 12}, padding: 8}
        }
      }
    },
    plugins: [{
      id: 'studyBarValues',
      afterDatasetsDraw(instance) {
        const {ctx} = instance;
        ctx.save();
        ctx.font = '12px monospace';
        ctx.fillStyle = style.getPropertyValue('--study-ink').trim();
        ctx.textBaseline = 'middle';
        instance.getDatasetMeta(0).data.forEach((bar, index) => {
          const value = instance.data.datasets[0].data[index];
          ctx.fillText(value.toFixed(3), bar.x + 5, bar.y);
        });
        ctx.restore();
      }
    }]
  });

  function selectCohort(index, animate) {
    const values = methods.map(method => method.values[index]);
    const minimum = Math.min(...values);
    const dataset = chart.data.datasets[0];
    dataset.data = values;
    dataset.backgroundColor = values.map(value => value === minimum ? highlight : fill);
    chart.options.animation = animate && !reduceMotion.matches ? {duration: 320, easing: 'easeOutQuart'} : false;
    chart.update();
    canvas.setAttribute('aria-label', `${cohorts[index]}. ${methods.map((method, i) => `${method.name} ${values[i].toFixed(3)} metres`).join(', ')}.`);
    lowest.textContent = `${methods[values.indexOf(minimum)].name} · ${minimum.toFixed(3)} m`;
    Array.from(table.rows).forEach(row => {
      Array.from(row.cells).forEach((cell, column) => cell.classList.toggle('cohort-active', column === index + 1));
    });
  }

  selectCohort(0, false);
  const valuesTable = card.querySelector('.accuracy-values');
  valuesTable.open = false;
  fields.addEventListener('change', event => selectCohort(Number(event.target.value), true));
  reduceMotion.addEventListener('change', () => {
    if (reduceMotion.matches) selectCohort(Number(fields.elements['accuracy-cohort'].value), false);
  });
}


function openAuditCounts() {
  const source = document.querySelector('#feature-source');
  const rows = Array.from(source.querySelector('tbody').rows);
  const dots = document.querySelector('.audit-graphic');
  const key = document.querySelectorAll('.audit-key strong');
  const field = document.querySelector('#audit-cohorts');
  function selectCountry(index) {
    const [selected, above, feasible, infeasible] = rows.map(row => Number(row.cells[index+1].textContent));
    const counts = [feasible, infeasible, selected-above];
    const cells = document.createDocumentFragment();
    for (const [category,count] of counts.entries()) {
      for (let i=0; i<count; i++) {
        const dot = document.createElement('i');
        dot.className = ['audit-yes','audit-no','audit-under'][category];
        cells.append(dot);
      }
      key[category].textContent = String(count);
    }
    dots.replaceChildren(cells);
    source.querySelectorAll('tr').forEach(row => Array.from(row.cells).forEach((cell,col) =>
      cell.classList.toggle('cohort-active',col===index+1)));
  }
  selectCountry(0);
  field.addEventListener('change', event => selectCountry(Number(event.target.value)));
  source.open = false;
  document.querySelector('#audit-explorer').hidden = false;
}

async function openProfile() {
  const figure = document.querySelector('.study-profile');
  const raw = await fetch('/web/assets/study/french-transect.json');
  if (!raw.ok) return;
  const {reconstruction,alternative,spacing} = await raw.json();
  const control = figure.querySelector('#profile-station');
  const canvas = figure.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const axisBottom = Math.floor(Math.min(...reconstruction,...alternative)/5)*5;
  const axisTop = Math.ceil(Math.max(...reconstruction,...alternative)/5)*5;
  const formatHeight = x => x.toFixed(2) + ' m';
  control.max = String(reconstruction.length-1);

  function draw() {
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const density = Math.min(2,devicePixelRatio || 1);
    canvas.width = Math.round(rect.width*density);
    canvas.height = Math.round(rect.height*density);
    ctx.setTransform(canvas.width/rect.width,0,0,canvas.height/rect.height,0,0);
    const w = rect.width, h = rect.height;
    const style = getComputedStyle(figure);
    const ink = style.getPropertyValue('--study-ink').trim();
    const accent = style.getPropertyValue('--study-accent').trim();
    const heightAt = v => 12 + (h-24)*(axisTop-v)/(axisTop-axisBottom);
    const follow = values => {
      ctx.beginPath();
      values.forEach((v,index) => {
        const x = index*w/(values.length-1), y = heightAt(v);
        if (index === 0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      });
    };
    // Fill the cross-section of the reconstructed surface down to the plot datum.
    follow(reconstruction);
    ctx.lineTo(w,heightAt(axisBottom));
    ctx.lineTo(0,heightAt(axisBottom));
    ctx.closePath();
    ctx.fillStyle = style.getPropertyValue('--study-shade').trim();
    ctx.fill();
    ctx.strokeStyle = style.getPropertyValue('--study-edge').trim();
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let v=axisBottom; v<=axisTop; v+=10) {
      const y = heightAt(v);
      ctx.moveTo(0,y); ctx.lineTo(w,y);
    }
    ctx.stroke();
    for (const [values,colour,pattern] of [[reconstruction,ink,[]],[alternative,accent,[5,3]]]) {
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2;
      ctx.setLineDash(pattern);
      follow(values);
      ctx.stroke();
    }
    ctx.font = '11px monospace';
    ctx.textAlign = 'right';
    for (const [level,baseline] of [[axisTop,10],[axisBottom,h-2]]) {
      const label = level + ' m';
      const width = ctx.measureText(label).width + 4;
      ctx.fillStyle = style.getPropertyValue('--study-surface').trim();
      ctx.fillRect(w-width,baseline-9,width,10);
      ctx.fillStyle = style.getPropertyValue('--study-muted').trim();
      ctx.fillText(label,w-2,baseline);
    }
  }

  const distance = document.querySelector('#profile-distance');
  const outputs = figure.querySelectorAll('#profile-values strong');
  function sample() {
    const index = Number(control.value);
    const position = (index * spacing).toFixed(1) + ' m';
    figure.style.setProperty('--station', (100*index/(reconstruction.length-1)) + '%');
    distance.value = position;
    outputs[0].textContent = formatHeight(reconstruction[index]);
    outputs[1].textContent = formatHeight(alternative[index]);
    control.setAttribute('aria-valuetext', position + ' along transect. Reconstruction ' + outputs[0].textContent + ', alternative ' + outputs[1].textContent + '.');
  }
  control.addEventListener('input',sample);
  for (const area of [figure.querySelector('.profile-strip'),figure.querySelector('.profile-plot')]) {
    const readPointer = event => {
      const bounds = area.getBoundingClientRect();
      control.value = String(Math.round((event.clientX-bounds.left)*(reconstruction.length-1)/bounds.width));
      sample();
    };
    area.addEventListener('pointerdown', event => {
      if (event.button!==0 || !event.isPrimary) return;
      readPointer(event);
      area.setPointerCapture(event.pointerId);
      control.focus({preventScroll:true});
    });
    area.addEventListener('pointermove', event => {
      if (area.hasPointerCapture(event.pointerId)) readPointer(event);
    });
  }
  figure.querySelector('#profile-data').hidden = false;
  figure.querySelector('.profile-series').hidden = false;
  figure.querySelector('.profile-instruction').hidden = false;
  figure.querySelector('#profile-span').textContent = ((reconstruction.length - 1) * spacing).toFixed(1) + ' m';
  figure.querySelector('.profile-strip .profile-marker').hidden = false;
  figure.classList.add('profile-ready');
  sample();
  new ResizeObserver(draw).observe(canvas);
  draw();
}

const study = document.querySelector('#research');
const observer = new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting) return;
  observer.disconnect();
  openAuditCounts();
  openProfile().catch(() => {});
  openChart().catch(() => {
    card.querySelector('#accuracy-explorer').hidden = true;
    card.querySelector('.accuracy-values').open = true;
  });
});
observer.observe(study);

let printDetails;
window.addEventListener('beforeprint', () => {
  if (printDetails) return;
  printDetails = new Map(Array.from(study.querySelectorAll('details'), detail => [detail,detail.open]));
  for (const detail of printDetails.keys()) detail.open = true;
});
window.addEventListener('afterprint', () => {
  if (!printDetails) return;
  for (const [detail,open] of printDetails) detail.open = open;
  printDetails = undefined;
});
