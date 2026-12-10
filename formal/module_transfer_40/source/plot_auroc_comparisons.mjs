import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';

const root = new URL('../../../', import.meta.url);
const results = JSON.parse(readFileSync(
  new URL('formal/module_transfer_40/results/factor_effects.json', root), 'utf8'
)).results;

const detectors = [
  ['desklib', 'Desklib'], ['fast_gpt2', 'Fast-GPT2'], ['roberta', 'RoBERTa'],
  ['superannotate', 'SuperAnnotate'], ['radar', 'RADAR'], ['mage', 'MAGE']
];
const workflows = ['D', 'R', 'M', 'S'];
const datasets = [
  { name: 'ASQA', color: '#146397', offset: -7, diamond: false },
  { name: 'LFRQA', color: '#a84b17', offset: 7, diamond: true }
];

function text(x, y, value, className = '', anchor = 'start') {
  return '<text x="' + x + '" y="' + y + '" class="' + className +
    '" text-anchor="' + anchor + '">' + value + '</text>';
}

function line(x1, y1, x2, y2, className) {
  return '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 +
    '" y2="' + y2 + '" class="' + className + '"/>';
}

function marker(x, y, color, diamond = false) {
  if (diamond) {
    return '<path d="M ' + x + ' ' + (y - 4.5) +
      ' l 4.5 4.5 -4.5 4.5 -4.5 -4.5 Z" fill="' + color + '"/>';
  }
  return '<circle cx="' + x + '" cy="' + y + '" r="4.2" fill="' + color + '"/>';
}

function scale(minimum, maximum, start, end) {
  return value => {
    assert.ok(value >= minimum && value <= maximum, 'Value outside the axis');
    return Number((start + (value - minimum) / (maximum - minimum) * (end - start)).toFixed(3));
  };
}

function interval(result, label, x, y, color, diamond = false) {
  const estimate = result.estimate * 100;
  const [lo, hi] = result.ci95.map(value => value * 100);
  assert.ok(lo <= estimate && estimate <= hi);
  const bounds = 'M ' + x(lo) + ' ' + y(lo) + ' L ' + x(hi) + ' ' + y(hi);
  const caps = [lo, hi].map(value => {
    const horizontal = x(lo) !== x(hi);
    const dx = horizontal ? 0 : 3;
    const dy = horizontal ? 3 : 0;
    return 'M ' + (x(value) - dx) + ' ' + (y(value) - dy) +
      ' L ' + (x(value) + dx) + ' ' + (y(value) + dy);
  });
  const tooltip = label + ': ' + estimate.toFixed(2) + ' pp [' + lo.toFixed(2) + ', ' + hi.toFixed(2) + ']';
  return '<g data-estimate="' + result.estimate + '" data-ci95="' + result.ci95.join(',') +
    '"><title>' + tooltip + '</title><path d="' + [bounds, ...caps].join(' ') +
    '" fill="none" stroke="' + color + '" stroke-width="1.5"/>' +
    marker(x(estimate), y(estimate), color, diamond) + '</g>';
}

function svg(height, title, description, items) {
  return [
    '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="' + height +
      '" viewBox="0 0 900 ' + height + '" role="img" aria-labelledby="title description">',
    '<title id="title">' + title + '</title>',
    '<desc id="description">' + description + '</desc>',
    '<style>text{font:14px Arial,sans-serif;fill:#16283b}.title{font-size:24px;font-weight:700}' +
      '.panel,.axis{font-weight:700}.tick,.note{font-size:13px;fill:#445469}' +
      '.grid{stroke:#dbe2ea}.zero{stroke:#536478;stroke-width:1.25}</style>',
    '<rect width="900" height="' + height + '" fill="#fff"/>',
    ...items, '</svg>', ''
  ].join('\n');
}

function generatorFigure() {
  const title = 'Generator switch · Qwen3.6 Plus → DeepSeek V4 Flash';
  const items = [
    text(25, 36, title, 'title'),
    text(25, 61, 'Vertical axis · AUROC(Qwen) − AUROC(DeepSeek), percentage points', 'axis'),
    text(25, 90, 'Fixed dataset'),
    ...datasets.flatMap(({ name, color, diamond }, index) => {
      const x = 135 + index * 82;
      return [marker(x, 85, color, diamond), text(x + 12, 90, name)];
    }),
    text(310, 90, 'Points and pointwise 95% paired bootstrap intervals', 'note')
  ];
  for (const [index, [key, label]] of detectors.entries()) {
    const left = 67 + (index % 3) * 280;
    const top = 138 + Math.floor(index / 3) * 183;
    const y = scale(-15, 50, top + 125, top);
    items.push(text(left, top - 12, label, 'panel'));
    for (const tick of [-10, 0, 10, 20, 30, 40, 50]) {
      items.push(line(left, y(tick), left + 230, y(tick), tick === 0 ? 'zero' : 'grid'));
      items.push(text(left - 8, y(tick) + 4, tick, 'tick', 'end'));
    }
    for (const [i, workflow] of workflows.entries()) {
      const x = left + 31 + i * 56;
      items.push(text(x, top + 142, workflow, 'tick', 'middle'));
      for (const { name, color, offset, diamond } of datasets) {
        const result = results[key].within_domain[name].generator_by_workflow[workflow].auroc_drop;
        items.push(interval(result, label + ' / ' + name + ' / ' + workflow,
          () => x + offset, y, color, diamond));
      }
    }
  }
  items.push(
    text(450, 498, 'Fixed workflow · D direct writing, R retrieval, M review, S planning', 'axis', 'middle'),
    text(450, 522, 'Above zero means lower AUROC after switching generators.', 'note', 'middle')
  );
  return svg(544, title, 'Generator comparisons at fixed dataset and workflow for six detectors.', items);
}

function crossDomainFigure() {
  const title = 'Dataset switch · ASQA → LFRQA';
  const x = scale(-30, 45, 145, 847);
  const items = [
    text(25, 36, title, 'title'),
    text(25, 62, 'Fixed generator · Qwen3.6 Plus     |     Fixed workflow · D direct writing'),
    text(25, 86, 'Points and pointwise 95% bootstrap intervals', 'note')
  ];
  for (const tick of [-30, -20, -10, 0, 10, 20, 30, 40]) {
    items.push(line(x(tick), 101, x(tick), 282, tick === 0 ? 'zero' : 'grid'));
    items.push(text(x(tick), 303, tick, 'tick', 'middle'));
  }
  for (const [index, [key, label]] of detectors.entries()) {
    const y = 119 + index * 28;
    const result = results[key].asqa_to_lfrqa_direct.Qwen.domain_thresholds.auroc_drop;
    items.push(text(132, y + 5, label, '', 'end'));
    items.push(interval(result, label, x, () => y, '#146397'));
  }
  items.push(
    text(495, 332, 'AUROC(ASQA) − AUROC(LFRQA), percentage points', 'axis', 'middle'),
    text(495, 354, 'Positive values indicate lower AUROC on LFRQA.', 'note', 'middle')
  );
  return svg(370, title, 'Cross-dataset comparisons with the generator and workflow held fixed.', items);
}

const figures = new Map([
  ['generator-switch-auroc.svg', generatorFigure()],
  ['cross-domain-auroc.svg', crossDomainFigure()]
]);
for (const [file, content] of figures) {
  writeFileSync(new URL('deliverables/figures/' + file, root), content);
}
