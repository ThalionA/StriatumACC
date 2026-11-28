'use strict';

// Board content is written by agents: build the DOM with textContent and
// createElement only, never innerHTML.

const $ = selector => document.querySelector(selector);
const statuses = {proposed: 'Proposed', ready: 'Ready', running: 'Running', checking: 'Needs checking',
  interpreted: 'Interpreted', blocked: 'Blocked', parked: 'Parked'};
const kinds = {question: 'Question', idea: 'Idea / extension', task: 'Analysis / task', meeting: 'Meeting / audit', machine: 'Machine', run: 'Run'};
const contributions = {comment: 'Comment', proposal: 'Proposed edit', pushback: 'Pushback', meeting: 'Meeting note'};
const fieldLabels = {title: 'Title', kind: 'Type', status: 'Status', summary: 'Notes', next_step: 'Next useful step',
  decision: 'Decision needed', decision_outcome: 'Decision recorded', owner: 'Owner', source: 'Sources',
  subject: 'Subject', priority: 'Priority', depends_on: 'Depends on', parent_id: 'Related question / task',
  machine_id: 'Machine', result: 'Current result', checked_at: 'Last verified / reported', done_when: 'Complete when'};
const subjects = {
  h: 'h · Manuscript narrative, figure architecture & meetings',
  a: 'a · Canonical state, branch integration & data pipeline',
  b: 'b · Corridor behaviour, top-camera video & movement controls',
  c: 'c · Two-timescale belief-state RL model & neural encoding',
  d: 'd · Unit modulation, trial-to-trial reliability & position decoding',
  e: 'e · TCA population ensembles & ablation sufficiency',
  f: 'f · Spike communication subspaces (spatial cca, temporal tcca & popsim)',
  g: 'g · LFP band power, PAC, cross-probe coherence & info theory',
  x: 'x · High-value extensions & salvageable legacy assets',
  admin: 'Board & multi-agent coordination',
  '': 'Unclassified'
};
const pillars = {
  p1: ['1 · Integrative Thesis, Paper Architecture & Pipeline Coherence (h, a)', ['h', 'a']],
  p2: ['2 · Behaviour, Video Kinematics & Two-Timescale RL Model (b, c)', ['b', 'c']],
  p3: ['3 · Local Neural Coding: Units, Stability, Decoding & TCA Ensembles (d, e)', ['d', 'e']],
  p4: ['4 · Inter-Area Communication: Spike CCA/tCCA, LFP & Extensions (f, g, x, admin)', ['f', 'g', 'x', 'admin', '']],
};
const pillarFor = item => Object.entries(pillars).find(([, [, keys]]) => keys.includes(item.subject || ''))?.[0] || 'p4';
const formValue = (item, field) => field === 'depends_on' ? (item[field] || []).join('\n') : norm(item[field]);
const FIELDS = Object.keys(fieldLabels);
const viewTitles = {all: 'The research, integrated in view.', question: 'Core scientific questions across the network.',
  task: 'Analyses, verifications and pipeline fixes.', idea: 'High-value extensions and mechanistic tests.',
  meeting: 'Meetings, audits and structural syntheses.', decisions: 'Where Theo’s scientific judgement decides.',
  machine: 'Machine capacity and workspace coordination.', run: 'Recorded runs and their evidence.',
  changed: 'What moved since you last looked.', parked: 'Set aside or retracted, with provenance preserved.'};
const statusOrder = Object.keys(statuses);
const kindRank = {question: 0, task: 1, idea: 2, meeting: 3, run: 4, machine: 5};
const dialog = $('#detail'), form = $('#item-form'), quick = $('#quick-form');

// ---------- Small helpers ----------

const norm = value => String(value ?? '').replace(/\r\n?/g, '\n');
const filled = value => Boolean(norm(value).trim());
const time = value => Date.parse(value) || 0;
const compareText = (a, b) => norm(a).localeCompare(norm(b), 'en-GB', {numeric: true, sensitivity: 'base'});
const lines = text => norm(text).split('\n').map(line => line.trim()).filter(Boolean);
const needsDecision = item => filled(item.decision) && item.status !== 'parked';
const kindLabel = kind => kinds[kind] || kind;
const statusLabel = status => statuses[status] || status;
const today = () => new Date().toISOString().slice(0, 10);
const cleanInline = text => norm(text).replace(/\*\*([^*]+)\*\*/g, '$1').replace(/`([^`]+)`/g, '$1');

function itemFigures(item) {
  const out = [];
  for (const line of lines(item.source)) {
    const noteMatch = line.match(/\s*\(([^()]*)\)$/);
    const key = line.replace(/\s*\([^()]*\)$/, '').trim();
    if (!/\.png$/i.test(key)) continue;
    const entry = (window.BOARD_SOURCES || {})[key];
    const url = entry && String(entry.url).startsWith('/static/evidence/') ? entry.url : null;
    const fallbackLabel = key.split('/').pop().replace(/\.png$/i, '').replace(/[_-]+/g, ' ');
    const label = noteMatch ? noteMatch[1].trim() : (entry?.label || fallbackLabel);
    out.push({key, line, url, label, captured_at: entry?.captured_at || ''});
  }
  return out;
}
const hasFigure = item => itemFigures(item).some(f => f.url);

const sorters = {
  priority: (a, b) => (kindRank[a.kind] ?? 3) - (kindRank[b.kind] ?? 3)
    || (Number(a.priority) || 4) - (Number(b.priority) || 4)
    || compareText(a.title, b.title),
  updated: (a, b) => time(b.updated_at) - time(a.updated_at),
  title: (a, b) => compareText(a.title, b.title),
  created: (a, b) => time(b.created_at) - time(a.created_at),
  oldest: (a, b) => time(a.created_at) - time(b.created_at),
};
const listColumns = {
  title: ['Title', (a, b) => compareText(a.title, b.title)],
  kind: ['Type', (a, b) => compareText(kindLabel(a.kind), kindLabel(b.kind))],
  status: ['Status', (a, b) => statusOrder.indexOf(a.status) - statusOrder.indexOf(b.status)],
  owner: ['Owner', (a, b) => compareText(a.owner, b.owner)],
  updated: ['Updated', (a, b) => time(a.updated_at) - time(b.updated_at)],
  comments: ['Comments', (a, b) => (a.comments || []).length - (b.comments || []).length],
};

function node(tag, text, className, props) {
  const element = Object.assign(document.createElement(tag), props);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

const link = (href, text) => node('a', text, '', {href, target: '_blank', rel: 'noopener noreferrer'});
const button = (text, className, onClick) => {
  const element = node('button', text, className, {type: 'button'});
  if (onClick) element.addEventListener('click', onClick);
  return element;
};

function absTime(value) {
  return new Date(value).toLocaleString('en-GB',
    {day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit'});
}

function relTime(value) {
  const then = new Date(value), now = new Date(), seconds = (now - then) / 1000;
  if (Number.isNaN(seconds)) return '';
  if (seconds < 60) return 'just now';
  if (seconds < 3600) return Math.floor(seconds / 60) + ' min ago';
  const dayStart = d => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const days = Math.round((dayStart(now) - dayStart(then)) / 86400000);
  if (days === 0) return Math.floor(seconds / 3600) + ' h ago';
  if (days === 1) return 'yesterday';
  const sameYear = then.getFullYear() === now.getFullYear();
  return then.toLocaleDateString('en-GB', {day: 'numeric', month: 'short', ...(!sameYear && {year: 'numeric'})});
}

const timeEl = value => node('time', relTime(value), '', {dateTime: value, title: absTime(value)});

function error(selector, message = '') {
  $(selector).textContent = message;
  $(selector).hidden = !message;
}

let toastTimer;
function toast(message) {
  const element = $('#toast');
  (dialog.open ? dialog : document.body).append(element);
  element.textContent = message;
  element.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { element.hidden = true; }, 3000);
}

async function copyText(text, message) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const previous = document.activeElement, area = node('textarea', undefined, 'offscreen', {value: text});
    (dialog.open ? dialog : document.body).append(area);
    area.select();
    const copied = document.execCommand('copy');
    area.remove();
    previous?.focus();
    if (!copied) return toast('Copy failed. Select the text and copy it by hand.');
  }
  toast(message);
}

function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  node('a', undefined, '', {href: url, download: name}).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function load(key) { try { return localStorage.getItem(key); } catch { return null; } }
function save(key, value) { try { localStorage.setItem(key, value); } catch { /* works without storage */ } }

async function api(path, method = 'GET', data) {
  const options = {method, headers: {'X-Board-Client': 'browser'}};
  if (data !== undefined) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(data);
  }
  const response = await fetch('/api/' + path, options);
  let result, message;
  try {
    result = await response.json();
  } catch {
    message = 'The server returned an unreadable response. Your edits have not been discarded.';
  }
  if (!message && response.ok) return result;
  if (!message) message = response.status === 409 ? 'Another person or agent changed this item.' : result.error || 'The request failed.';
  throw Object.assign(new Error(message), {status: response.status});
}

// ---------- State ----------

let items = [], view = 'all';
let statusFilter = null;
let listSort = null;
let layout = load('striatum-board-layout') === 'list' ? 'list' : 'board';
let sortKey = load('striatum-board-sort') in sorters ? load('striatum-board-sort') : 'priority';
let current = null, mode = 'read', base = null, dirty = false, writing = false;
let activeFigIdx = 0, stackAllFigs = false;
let seen = {};
try { seen = JSON.parse(load('striatum-board-seen')) || {}; } catch { /* start empty */ }
let baseline = load('striatum-board-baseline');

const isChanged = item => time(item.updated_at) > Math.max(time(seen[item.id]), time(baseline));
const author = () => $('#author').value.trim() || 'Theo';

function markSeen(item) {
  seen[item.id] = item.updated_at;
  save('striatum-board-seen', JSON.stringify(seen));
}

// ---------- Board and list ----------

function matchesView(item) {
  if (view === 'all') return !['machine', 'run'].includes(item.kind);
  if (view === 'decisions') return needsDecision(item);
  if (view === 'parked') return item.status === 'parked';
  if (view === 'changed') return isChanged(item);
  return item.kind === view;
}

function matchesSearch(item, query) {
  const comments = (item.comments || []).flatMap(c => [c.body, c.author]);
  return !query || [item.title, item.summary, item.next_step, item.decision, item.owner, item.source, item.id,
    item.author, item.result, item.done_when, item.decision_outcome, item.subject, item.priority, ...(item.depends_on || []), ...comments].join('\n').toLowerCase().includes(query);
}

function visibleItems() {
  const query = $('#search').value.trim().toLowerCase();
  const scoped = items.filter(item => matchesView(item) && matchesSearch(item, query) && (!$('#subject-filter').value || item.subject === $('#subject-filter').value));
  const chip = item => !statusFilter
    || (statusFilter === 'decision' ? needsDecision(item)
      : statusFilter === 'figure' ? hasFigure(item)
      : item.status === statusFilter);
  return {scoped, shown: scoped.filter(chip).sort(sorters[sortKey])};
}

function orderHierarchically(group) {
  const byId = new Map(group.map(item => [item.id, item]));
  const childrenOf = new Map();
  const roots = [];
  for (const item of group) {
    if (item.parent_id && byId.has(item.parent_id)) {
      if (!childrenOf.has(item.parent_id)) childrenOf.set(item.parent_id, []);
      childrenOf.get(item.parent_id).push(item);
    } else {
      roots.push(item);
    }
  }
  const out = [], visited = new Set();
  function walk(list, depth) {
    for (const item of list) {
      if (visited.has(item.id)) continue;
      visited.add(item.id);
      out.push({item, depth});
      const kids = childrenOf.get(item.id);
      if (kids) walk(kids, Math.min(depth + 1, 2));
    }
  }
  walk(roots, 0);
  for (const item of group) {
    if (!visited.has(item.id)) out.push({item, depth: 0});
  }
  return out;
}

function render() {
  const focused = document.activeElement?.closest('[data-id]')?.dataset.id;
  const {scoped, shown} = visibleItems();
  const changed = items.filter(isChanged).length;
  $('#count-all').textContent = items.filter(i => !['machine', 'run'].includes(i.kind)).length;
  $('#count-decisions').textContent = items.filter(needsDecision).length;
  $('#count-changed').textContent = changed;
  $('#mark-seen').disabled = !changed;
  for (const chip of $('#chips').children) {
    const key = chip.dataset.status;
    chip.lastChild.textContent = scoped.filter(
      key === 'decision' ? needsDecision : key === 'figure' ? hasFigure : i => i.status === key
    ).length;
    chip.setAttribute('aria-pressed', String(statusFilter === key));
  }
  $('#match-count').textContent = shown.length === items.length ? `${items.length} cards` : `${shown.length} of ${items.length}`;
  $('#empty').hidden = shown.length > 0;
  $('#board').hidden = layout !== 'board' || !shown.length;
  $('#list').hidden = layout !== 'list' || !shown.length;
  for (const toggle of document.querySelectorAll('[data-layout]')) {
    toggle.setAttribute('aria-pressed', String(toggle.dataset.layout === layout));
  }
  if (layout === 'board') renderBoard(shown); else renderList(shown);
  if (focused) focusCard(focused);
}

function focusCard(id) {
  const target = id && document.querySelector(`#${layout} [data-id="${CSS.escape(id)}"] a`);
  target?.focus({preventScroll: true});
  return Boolean(target);
}

const itemLink = item => node('a', item.title, 'card-link', {href: '#item/' + encodeURIComponent(item.id)});

function changedDot() {
  const dot = node('span', undefined, 'dot', {title: 'Updated since you last looked'});
  dot.append(node('span', 'Updated since you last looked', 'sr-only'));
  return dot;
}

function commentSummary(item) {
  const comments = item.comments || [], pushback = comments.filter(c => c.kind === 'pushback').length;
  return `${comments.length} comment${comments.length === 1 ? '' : 's'}` + (pushback ? ` · ${pushback} pushback` : '');
}

function labelled(className, label, text) {
  const paragraph = node('p', undefined, className);
  paragraph.append(node('b', label), cleanInline(text));
  return paragraph;
}

function shortParentTitle(parent) {
  const t = norm(parent?.title || '');
  return t.length > 52 ? t.slice(0, 50) + '…' : t;
}

function card(entryOrItem) {
  const item = entryOrItem.item || entryOrItem;
  const depth = entryOrItem.depth || 0;
  const figs = itemFigures(item).filter(f => f.url);
  const classes = ['card', item.kind === 'question' ? 'card-question' : '', depth === 1 ? 'card-child' : depth >= 2 ? 'card-grandchild' : '', figs.length ? 'card-has-fig' : ''].filter(Boolean).join(' ');
  const element = node('article', undefined, classes);
  element.dataset.id = item.id;
  const top = node('div', undefined, 'card-top'), title = node('h3');
  const metaLeft = node('span', undefined, 'card-meta-left');
  metaLeft.append(node('span', kindLabel(item.kind), 'kind'));
  if (filled(item.priority)) metaLeft.append(node('span', 'P' + item.priority, 'pri-badge pri-' + item.priority));
  top.append(metaLeft);
  const pill = node('span', statusLabel(item.status), 'pill');
  pill.dataset.status = item.status;
  top.append(pill);
  if (isChanged(item)) top.append(changedDot());
  title.append(itemLink(item));
  element.append(top);
  if (item.parent_id) {
    const parent = items.find(i => i.id === item.parent_id);
    if (parent) element.append(node('p', '↳ ' + shortParentTitle(parent), 'card-parent'));
  }
  element.append(title);

  if (figs.length) {
    const figBox = node('div', undefined, 'card-figure');
    const imgWrap = node('div', undefined, 'card-figure-img-wrap');
    imgWrap.append(node('img', undefined, '', {src: figs[0].url, alt: figs[0].label, loading: 'lazy'}));
    if (figs.length > 1) {
      imgWrap.append(node('span', `${figs.length} figures`, 'fig-count-badge'));
    }
    figBox.append(imgWrap);
    if (figs[0].label) {
      figBox.append(node('p', figs[0].label, 'card-figure-caption'));
    }
    element.append(figBox);
  }

  if (filled(item.result)) element.append(labelled('card-summary', 'Takeaway: ', item.result));
  else if (filled(item.summary)) element.append(node('p', cleanInline(item.summary), 'card-summary'));
  if (filled(item.decision)) element.append(labelled('card-decision', 'Decision needed: ', item.decision));
  else if (filled(item.next_step)) element.append(labelled('card-next', 'Next: ', item.next_step));
  const footer = node('div', undefined, 'card-footer');
  const subjShort = (subjects[item.subject || ''] || '').split(' · ')[0] || '';
  if (subjShort && subjShort !== 'Unclassified') footer.append(node('span', 'Subject ' + subjShort, 'subj-tag'));
  footer.append(node('span', commentSummary(item)), timeEl(item.updated_at));
  element.append(footer);
  return element;
}

function renderBoard(shown) {
  const grouping = $('#group-by').value;
  $('#board').classList.toggle('board-threads', grouping === 'thread');
  $('#board').classList.toggle('board-pillars', grouping === 'pillar');
  if (grouping === 'thread') {
    const activeSubjects = Object.entries(subjects).filter(([key]) => shown.some(item => (item.subject || '') === key));
    $('#board').replaceChildren(...activeSubjects.map(([subjKey, label]) => {
      const group = shown.filter(item => (item.subject || '') === subjKey);
      const section = node('section', undefined, 'thread-section');
      section.dataset.status = subjKey;
      const head = node('div', undefined, 'thread-head');
      const titleH2 = node('h2', label);
      head.append(titleH2, node('span', `${group.length} card${group.length === 1 ? '' : 's'}`, 'count'));
      section.append(head);
      const rootQuestions = group.filter(i => i.kind === 'question');
      const rest = group.filter(i => i.kind !== 'question');
      if (rootQuestions.length) {
        const bannerGrid = node('div', undefined, 'thread-questions');
        bannerGrid.append(...rootQuestions.map(q => card({item: q, depth: 0})));
        section.append(bannerGrid);
      }
      if (rest.length) {
        const ordered = orderHierarchically(rest);
        const grid = node('div', undefined, 'thread-grid');
        grid.append(...ordered.map(card));
        section.append(grid);
      }
      return section;
    }));
    return;
  }

  let groups;
  if (grouping === 'pillar') {
    groups = Object.entries(pillars)
      .map(([key, [label]]) => [key, label, shown.filter(item => pillarFor(item) === key)])
      .filter(([key, , list]) => list.length > 0 || key !== 'p4');
  } else if (grouping === 'subject') {
    groups = Object.entries(subjects)
      .map(([key, label]) => [key, label, shown.filter(item => (item.subject || '') === key)])
      .filter(([, , list]) => list.length > 0);
  } else {
    groups = Object.entries(statuses)
      .map(([key, label]) => [key, label, shown.filter(item => item.status === key)]);
  }

  $('#board').replaceChildren(...groups.map(([status, label, group]) => {
    const column = node('section', undefined, group.length ? 'column' : 'column collapsed');
    column.dataset.status = status;
    column.setAttribute('aria-label', `${label}: ${group.length}`);
    const head = node('h2', undefined, 'column-head');
    head.append(node('span', label), node('span', String(group.length), 'count'));
    const ordered = grouping === 'status' ? group.map(item => ({item, depth: 0})) : orderHierarchically(group);
    column.append(head, ...ordered.map(card));
    return column;
  }));
}

function renderList(shown) {
  const rows = listSort ? [...shown].sort((a, b) => listColumns[listSort.key][1](a, b) * listSort.dir) : shown;
  const head = node('tr'), body = node('tbody'), thead = node('thead'), table = node('table');
  for (const [key, [label]] of Object.entries(listColumns)) {
    const th = node('th', undefined, '', {scope: 'col'}), sortButton = button(label);
    sortButton.dataset.sort = key;
    if (listSort?.key === key) {
      th.setAttribute('aria-sort', listSort.dir > 0 ? 'ascending' : 'descending');
      sortButton.append(listSort.dir > 0 ? ' ↑' : ' ↓');
    }
    th.append(sortButton);
    head.append(th);
  }
  for (const item of rows) {
    const title = node('td', undefined, 'title'), pill = node('span', statusLabel(item.status), 'pill');
    if (isChanged(item)) title.append(changedDot());
    title.append(itemLink(item));
    pill.dataset.status = item.status;
    const cells = [title, node('td', kindLabel(item.kind)), node('td'), node('td', item.owner || 'Unassigned'),
      node('td'), node('td', commentSummary(item))];
    cells[2].append(pill);
    cells[4].append(timeEl(item.updated_at));
    Object.values(listColumns).forEach(([label], index) => { cells[index].dataset.label = label; });
    const row = node('tr');
    row.dataset.id = item.id;
    row.append(...cells);
    body.append(row);
  }
  thead.append(head);
  table.append(thead, body);
  $('#list').replaceChildren(table);
}

function openFromClick(event) {
  const target = event.target.closest('[data-id]');
  if (!target || event.target.closest('a') || getSelection().toString()) return;
  location.hash = 'item/' + encodeURIComponent(target.dataset.id);
}

async function refresh() {
  try {
    const data = await api('board');
    items = data.items;
    if (current && mode === 'read' && !writing && !hasDraft()) {
      const latest = items.find(item => item.id === current.id);
      if (latest && latest.version !== current.version) {
        current = latest;
        renderRead();
        renderComments();
      }
      renderRelations();
    }
    if (baseline === null) {
      baseline = data.updated_at || new Date().toISOString();
      save('striatum-board-baseline', baseline);
    }
    render();
    $('#sync').textContent = 'Connected · updated ' + new Date().toLocaleTimeString('en-GB', {hour: '2-digit', minute: '2-digit'});
    error('#error');
  } catch (err) {
    error('#error', err.message);
    $('#sync').textContent = 'Offline · showing last fetched record';
  }
}

// ---------- Rich text, figures and sources ----------

function appendInlineFormatted(parent, text) {
  const tokenRe = /(\*\*[^*\n]+\*\*|`[^`\n]+`|https?:\/\/[^\s<>"']+)/g;
  let last = 0;
  for (const match of text.matchAll(tokenRe)) {
    if (match.index > last) parent.append(text.slice(last, match.index));
    const tok = match[0];
    if (tok.startsWith('**') && tok.endsWith('**')) {
      parent.append(node('strong', tok.slice(2, -2)));
    } else if (tok.startsWith('`') && tok.endsWith('`')) {
      parent.append(node('code', tok.slice(1, -1), 'inline-code'));
    } else {
      const url = tok.replace(/[.,;:!?)\]]+$/, '');
      parent.append(link(url, url));
      if (url.length < tok.length) parent.append(tok.slice(url.length));
    }
    last = match.index + tok.length;
  }
  if (last < text.length) parent.append(text.slice(last));
}

function linkify(parent, text) {
  appendInlineFormatted(parent, text);
}

function renderText(container, text) {
  const bullet = /^\s*[-•*]\s+/;
  const headingLine = /^#{1,3}\s+(.+)$/;
  const labelHeading = /^(Figure legend|Legend|Method|Protocol|Panels|Question & scope|Key findings|What survived|What was refuted|Limitations|Context):\s*(.*)$/i;
  for (const block of norm(text).split(/\n\s*\n/)) {
    let list = null, paragraph = null;
    for (const line of block.split('\n')) {
      const trimmed = line.trim();
      const hMatch = trimmed.match(headingLine);
      const lMatch = trimmed.match(labelHeading);
      if (hMatch) {
        list = null;
        paragraph = null;
        container.append(node('h4', cleanInline(hMatch[1]), 'notes-subheading'));
      } else if (lMatch && !bullet.test(line)) {
        list = null;
        paragraph = null;
        container.append(node('h4', lMatch[1], 'notes-subheading'));
        if (lMatch[2].trim()) {
          container.append(paragraph = node('p'));
          linkify(paragraph, lMatch[2].trim());
        }
      } else if (bullet.test(line)) {
        if (!list) container.append(list = node('ul'));
        paragraph = null;
        list.append(node('li'));
        linkify(list.lastChild, line.replace(bullet, ''));
      } else if (list && /^\s+\S/.test(line)) {
        linkify(list.lastChild, ' ' + line.trim());
      } else if (trimmed) {
        list = null;
        if (paragraph) paragraph.append('\n'); else container.append(paragraph = node('p'));
        linkify(paragraph, line);
      }
    }
  }
}

function renderFigures() {
  const box = $('#read-figures');
  const figs = itemFigures(current).filter(f => f.url);
  box.replaceChildren();
  if (!figs.length) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  if (activeFigIdx >= figs.length) activeFigIdx = 0;

  const topBar = node('div', undefined, 'hero-figures-bar');
  const titleSpan = node('span', figs.length === 1 ? 'Figure · Front & Center' : `Figures (${figs.length})`, 'hero-figures-title');
  topBar.append(titleSpan);
  if (figs.length > 1) {
    const toggleBtn = button(stackAllFigs ? 'Single-figure view' : `Show all ${figs.length} stacked`, 'small', () => {
      stackAllFigs = !stackAllFigs;
      renderFigures();
    });
    topBar.append(toggleBtn);
  }
  box.append(topBar);

  if (figs.length > 1 && !stackAllFigs) {
    const tabs = node('div', undefined, 'hero-figure-tabs');
    figs.forEach((f, idx) => {
      const tab = button(`${idx + 1}. ${f.label}`, idx === activeFigIdx ? 'fig-tab active' : 'fig-tab', () => {
        activeFigIdx = idx;
        renderFigures();
      });
      tabs.append(tab);
    });
    box.append(tabs);
  }

  const shownFigs = stackAllFigs ? figs : [figs[activeFigIdx]];
  for (const [i, f] of shownFigs.entries()) {
    const idx = stackAllFigs ? i : activeFigIdx;
    const stage = node('figure', undefined, 'hero-figure-stage');
    const figHead = node('figcaption', undefined, 'hero-figure-caption');
    const leftLabel = node('strong', figs.length > 1 ? `Figure ${idx + 1} of ${figs.length}: ${f.label}` : f.label);
    const openLink = link(f.url, 'Open full size ↗');
    openLink.className = 'hero-figure-open';
    figHead.append(leftLabel, openLink);
    const imgLink = link(f.url);
    imgLink.className = 'hero-figure-link';
    imgLink.append(node('img', undefined, 'hero-figure-img', {src: f.url, alt: f.label}));
    stage.append(figHead, imgLink);
    box.append(stage);
  }
}

function renderSources() {
  const list = $('#read-sources'), sourceLines = lines(current.source);
  list.replaceChildren(...(sourceLines.length ? [] : [node('li', 'No sources recorded.', 'muted')]));
  for (const line of sourceLines) {
    const key = line.replace(/\s*\([^()]*\)$/, '').trim();
    const entry = (window.BOARD_SOURCES || {})[key], row = node('li', undefined, 'source');
    if (entry && String(entry.url).startsWith('/static/evidence/')) {
      row.append(link(entry.url, line));
      if (entry.captured_at) row.append(node('small', 'Snapshot: ' + absTime(entry.captured_at)));
    } else if (/^https?:\/\//i.test(key)) {
      row.append(link(key, line));
    } else {
      row.append(node('code', line), button('Copy path', 'small', () => copyText(key, 'Path copied')),
        node('small', 'Repository path'));
    }
    list.append(row);
  }
}

// ---------- Detail dialog ----------

function lockForms(locked) {
  writing = locked;
  dialog.querySelectorAll('input, textarea, select, button').forEach(el => { el.disabled = locked; });
}

function hasDraft() {
  return (mode === 'edit' && dirty) || filled($('#comment-form').elements.body.value)
    || filled(quick.elements.resume_reason.value);
}

const snapshot = item => Object.fromEntries(FIELDS.map(field => [field, formValue(item, field)]));

function setMode(next) {
  mode = next;
  $('#read-view').hidden = next !== 'read';
  form.hidden = next !== 'edit';
  $('#edit').hidden = next !== 'read' || !current;
  $('#copy-link').hidden = !current;
}

function renderHeader() {
  const pill = $('#dialog-status');
  $('#dialog-eyebrow').textContent = current ? kindLabel(current.kind).toUpperCase() : 'SHARED WORKSPACE';
  $('#dialog-title').textContent = current ? current.title : 'Add to the board';
  $('#dialog-owner').textContent = current ? (current.owner ? 'Owner: ' + current.owner : 'Unassigned') : '';
  $('#tab-history').hidden = pill.hidden = !current;
  if (current) {
    pill.textContent = statusLabel(current.status);
    pill.dataset.status = current.status;
  }
}

function renderMeta() {
  const rows = [['Created', absTime(current.created_at)],
    ['Last updated', `${absTime(current.updated_at)} (${relTime(current.updated_at)})`],
    ['Subject', subjects[current.subject || '']], ['Priority', current.priority || 'Not set'],
    ['Last verified / reported', current.checked_at ? absTime(current.checked_at) : 'Not recorded'], ['Revision', current.version], ['Card id', current.id], ['Last edited by', current.author || 'Unspecified']];
  $('#read-meta').replaceChildren(...rows.flatMap(([term, value]) => [node('dt', term), node('dd', String(value))]));
}

function renderRead() {
  renderHeader();
  renderFigures();
  const hasFigs = itemFigures(current).some(f => f.url);
  $('#read-notes-heading').textContent = hasFigs ? 'Figure legend & method'
    : current.kind === 'question' ? 'Question & scope'
    : current.kind === 'meeting' ? 'Meeting notes & synthesis'
    : 'Method & notes';
  const notes = $('#read-notes');
  notes.replaceChildren();
  if (filled(current.summary)) renderText(notes, current.summary);
  else notes.append(node('p', 'No notes yet.', 'muted'));
  for (const [selector, text] of [['#read-result', current.result], ['#read-next', current.next_step], ['#read-decision', current.decision],
    ['#read-outcome', current.decision_outcome], ['#read-done', current.done_when]]) {
    const body = $(selector + ' .body');
    $(selector).hidden = !filled(text);
    body.replaceChildren();
    renderText(body, text);
  }
  $('#read-checked').textContent = current.checked_at ? 'Last verified / reported: ' + absTime(current.checked_at) : '';
  if (current.checked_at && (current.comments || []).some(c => time(c.created_at) > time(current.checked_at))) {
    $('#read-checked').append(' · Discussion has newer entries; review them before acting.');
  }
  renderRelations();
  renderSources();
  renderMeta();
  quick.reset();
  quick.elements.status.value = current.status;
  showResume(false);
}

function renderRelations() {
  const box = $('#read-relations');
  box.replaceChildren();
  const refs = [['Parent', current.parent_id], ['Machine', current.machine_id],
    ...(current.depends_on || []).map(id => ['Prerequisite', id])];
  const children = items.filter(i => i.parent_id === current.id || i.machine_id === current.id);
  refs.push(...children.map(i => [i.kind === 'run' ? 'Run' : 'Related work', i.id]));
  for (const [label, id] of refs.filter(([, id]) => id)) {
    const target = items.find(i => i.id === id), row = node('p');
    row.append(label + ': ', itemLink(target || {id, title: id}));
    if (target) row.append(' — ' + statusLabel(target.status));
    box.append(row);
  }
  box.hidden = !box.children.length;
}

function populateReferences() {
  for (const name of ['parent_id', 'machine_id']) {
    const select = form.elements[name];
    select.replaceChildren(new Option('None', ''));
    for (const item of items.filter(i => i.id !== current?.id && (name !== 'machine_id' || i.kind === 'machine'))) {
      select.append(new Option(item.title, item.id));
    }
  }
  const picker = $('#dependency-picker');
  picker.replaceChildren(new Option('Add a prerequisite…', ''));
  for (const item of items.filter(i => i.id !== current?.id)) picker.append(new Option(item.title, item.id));
}

function setFormField(field, value) {
  const input = form.elements[field];
  if (['parent_id', 'machine_id'].includes(field) && value
      && !Array.from(input.options).some(option => option.value === value)) {
    input.append(new Option(items.find(item => item.id === value)?.title || value, value));
  }
  input.value = value;
}

function showResume(show) {
  $('#quick-resume-label').hidden = $('#quick-resume-save').hidden = !show;
  quick.elements.resume_reason.required = show;
}

function renderComments() {
  const comments = current?.comments || [];
  $('#comment-count').textContent = comments.length;
  $('#comments').replaceChildren(...comments.map(comment => {
    const element = node('article', undefined, 'comment');
    const head = node('div', undefined, 'comment-heading'), body = node('div', undefined, 'comment-body notes');
    element.dataset.kind = comment.kind;
    head.append(node('strong', comment.author), node('span', contributions[comment.kind] || comment.kind),
      timeEl(comment.created_at));
    renderText(body, comment.body);
    element.append(head, body);
    return element;
  }));
  if (!comments.length) $('#comments').append(node('p', 'No contributions yet.', 'muted'));
  $('#comment-form').hidden = !current;
  $('#new-comment-hint').hidden = Boolean(current);
}

function showTab(name) {
  for (const tab of ['discussion', 'history']) {
    $('#tab-' + tab).setAttribute('aria-selected', String(tab === name));
    $('#panel-' + tab).hidden = tab !== name;
  }
  if (name === 'history' && current) loadHistory();
}

async function loadHistory() {
  const box = $('#history'), id = current.id;
  box.replaceChildren(node('p', 'Loading history…', 'muted'));
  let data;
  try {
    data = await api('items/' + encodeURIComponent(id) + '/history');
  } catch {
    data = null;
  }
  if (current?.id !== id) return;
  if (!data) return box.replaceChildren(node('p', 'History is unavailable on this server version.', 'muted'));
  const events = [...(data.events || [])].reverse(), list = node('ol', undefined, 'history');
  list.append(...events.map(historyEntry));
  box.replaceChildren(events.length ? list : node('p', 'No recorded events.', 'muted'));
}

function historyEntry(event) {
  const entry = node('li', undefined, 'event'), details = event.details || {}, who = event.author || 'Unspecified';
  entry.append(timeEl(event.created_at));
  if (event.action === 'comment') {
    const kind = contributions[details.kind] || details.kind || 'comment';
    entry.append(node('p', `${who} added a ${kind.toLowerCase()}`));
  } else if (event.action !== 'update') {
    entry.append(node('p', 'Created by ' + who));
  } else {
    const before = details.before || {}, after = details.after || {};
    const changed = Object.keys({...before, ...after}).filter(key =>
      !['version', 'updated_at', 'author', 'comments'].includes(key) && norm(before[key]) !== norm(after[key]));
    entry.append(node('p', changed.length
      ? `${who} edited ${changed.map(key => fieldLabels[key] || key).join(', ')}` : `${who} saved without changes`));
    for (const key of changed) {
      const show = value => key === 'status' ? statusLabel(value) : key === 'kind' ? kindLabel(value) : norm(value);
      const fold = node('details'), summary = node('summary', fieldLabels[key] || key);
      if (key === 'status' || key === 'kind') summary.append(`: ${show(before[key])} → ${show(after[key])}`);
      fold.append(summary, node('p', 'Before', 'diff-label'), node('div', show(before[key]) || '(empty)', 'diff old'),
        node('p', 'After', 'diff-label'), node('div', show(after[key]) || '(empty)', 'diff new'));
      entry.append(fold);
    }
    if (filled(details.resume_reason)) entry.append(labelled('resume-reason', 'Reason to resume: ', details.resume_reason));
  }
  return entry;
}

async function openItem(id) {
  let item = null;
  if (id) {
    try {
      item = await api('items/' + encodeURIComponent(id));
    } catch (err) {
      error('#error', err.status === 404 ? `There is no card with id “${id}” on this board.` : err.message);
      if (location.hash) history.replaceState(null, '', location.pathname + location.search);
      return;
    }
  }
  current = item;
  activeFigIdx = 0;
  stackAllFigs = false;
  ['#save-error', '#comment-error', '#quick-error'].forEach(selector => error(selector));
  $('#comment-form').reset();
  renderHeader();
  renderComments();
  showTab('discussion');
  if (item) {
    markSeen(item);
    renderRead();
    setMode('read');
  } else {
    startEdit();
  }
  if (!dialog.open) dialog.showModal();
  (item ? $('#edit') : form.elements.title).focus();
  render();
}

function clearConflicts() {
  form.querySelectorAll('.conflict').forEach(box => box.remove());
  $('#merge-note').hidden = true;
}

function startEdit() {
  form.reset();
  clearConflicts();
  error('#save-error');
  populateReferences();
  form.elements.subject.value = '';
  if (current) FIELDS.forEach(field => { setFormField(field, formValue(current, field)); });
  else if (['question', 'idea', 'task', 'meeting', 'machine', 'run'].includes(view)) form.elements.kind.value = view;
  base = current ? snapshot(current) : null;
  dirty = false;
  $('#item-meta').textContent = current ? `Editing revision ${current.version} · ${current.id}`
    : 'Saved to the shared board for you and your agents.';
  resumeVisibility();
  setMode('edit');
}

function resumeVisibility() {
  const show = current?.status === 'parked' && form.elements.status.value !== 'parked';
  $('#resume-label').hidden = !show;
  form.elements.resume_reason.required = show;
}

function showTheirs(field, value) {
  const box = node('div', undefined, 'conflict');
  const text = field === 'kind' ? kindLabel(value) : field === 'status' ? statusLabel(value) : value;
  box.append(node('p', 'Their version:', 'conflict-label'), node('div', text || '(empty)', 'theirs'),
    button('Use theirs', 'small', () => {
      setFormField(field, value);
      dirty = true;
      box.remove();
    }));
  form.elements[field].closest('label').after(box);
}

async function merge() {
  let remote;
  try {
    remote = await api('items/' + encodeURIComponent(current.id));
  } catch (err) {
    return error('#save-error', `This card changed elsewhere and the latest version could not be loaded (${err.message}). Your draft is still here.`);
  }
  const theirs = snapshot(remote), taken = [], clashes = [];
  clearConflicts();
  for (const field of FIELDS) {
    const mine = norm(form.elements[field].value);
    if (mine === base[field] && theirs[field] !== base[field]) {
      setFormField(field, theirs[field]);
      taken.push(fieldLabels[field]);
    } else if (mine !== base[field] && theirs[field] !== base[field] && theirs[field] !== mine) {
      showTheirs(field, theirs[field]);
      clashes.push(fieldLabels[field]);
    }
  }
  current = remote;
  base = theirs;
  renderHeader();
  renderComments();
  resumeVisibility();
  $('#item-meta').textContent = `Editing revision ${current.version} · ${current.id}`;
  const note = [`${remote.author || 'Someone'} saved a newer version (revision ${remote.version}) while you were editing.`];
  if (taken.length) note.push(`Their changes to ${taken.join(', ')} are now in your draft.`);
  note.push(clashes.length ? `You both changed ${clashes.join(', ')}: your text is kept and theirs is shown underneath.`
    : 'Your own changes are kept.');
  note.push('Nothing is saved yet: review, then save again.');
  $('#merge-note').textContent = note.join(' ');
  $('#merge-note').hidden = false;
}

async function quickSave() {
  error('#quick-error');
  const data = {version: current.version, status: quick.elements.status.value, author: author()};
  if (filled(quick.elements.resume_reason.value)) data.resume_reason = quick.elements.resume_reason.value.trim();
  lockForms(true);
  try {
    current = await api('items/' + encodeURIComponent(current.id), 'PATCH', data);
    markSeen(current);
    renderRead();
    toast('Moved to ' + statusLabel(current.status));
    if (!$('#panel-history').hidden) loadHistory();
    refresh();
  } catch (err) {
    if (err.status !== 409) return error('#quick-error', err.message);
    try { current = await api('items/' + encodeURIComponent(current.id)); } catch { /* keep what we have */ }
    renderRead();
    renderComments();
    error('#quick-error', 'This card changed elsewhere. The latest version is shown; choose the status again.');
  } finally {
    lockForms(false);
  }
}

function closeDialog(fromHistory = false) {
  if (writing || (hasDraft() && !confirm('Close without saving your unfinished changes?'))) {
    if (fromHistory && current) history.pushState(null, '', '#item/' + encodeURIComponent(current.id));
    return;
  }
  dirty = false;
  dialog.close();
}

function route() {
  const match = location.hash.match(/^#item\/(.+)$/);
  if (!match) return dialog.open && current && closeDialog(true);
  let id = match[1];
  try { id = decodeURIComponent(id); } catch { /* use as typed */ }
  if (!dialog.open || current?.id !== id) openItem(id);
}

// ---------- Markdown export ----------

function markdown(shown) {
  const query = $('#search').value.trim();
  const scope = [$('#views .selected').firstChild.textContent.trim()];
  if (statusFilter) scope.push(statusFilter === 'decision' ? 'Decision needed' : statusFilter === 'figure' ? 'With figures' : statusLabel(statusFilter));
  if ($('#subject-filter').value) scope.push(subjects[$('#subject-filter').value]);
  if (query) scope.push(`search “${query}”`);
  const out = ['# Striatum–ACC research board', '',
    `Exported ${absTime(new Date())} · ${shown.length} of ${items.length} cards · ${scope.join(' · ')}`, ''];
  for (const [status, label] of Object.entries(statuses)) {
    const group = shown.filter(item => item.status === status);
    if (group.length) out.push(`## ${label} (${group.length})`, '');
    for (const item of group) {
      const comments = item.comments || [], sources = lines(item.source);
      out.push(`### ${item.title}`, '',
        `${kindLabel(item.kind)} · ${label} · Owner: ${item.owner || 'Unassigned'} · Updated ${absTime(item.updated_at)}`, '');
      for (const field of ['subject', 'priority', 'result', 'checked_at', 'done_when', 'decision_outcome', 'parent_id', 'machine_id']) {
        if (filled(item[field])) out.push('**' + fieldLabels[field] + ':** ' + norm(item[field]).trim(), '');
      }
      if ((item.depends_on || []).length) out.push('**Prerequisites:**', ...item.depends_on.map(id =>
        '- ' + (items.find(i => i.id === id)?.title || id) + ' (' + location.origin + '/#item/' + id + ')'), '');
      if (filled(item.summary)) out.push(norm(item.summary).trim(), '');
      if (filled(item.next_step)) out.push('**Next useful step:** ' + norm(item.next_step).trim(), '');
      if (filled(item.decision)) out.push('**Decision needed:** ' + norm(item.decision).trim(), '');
      if (sources.length) out.push('**Sources:**', ...sources.map(line => '- ' + line), '');
      if (comments.length) out.push(`**Discussion (${comments.length}):**`, '');
      for (const c of comments) {
        out.push(`${c.author} · ${contributions[c.kind] || c.kind} · ${absTime(c.created_at)}`, '',
          ...norm(c.body).trim().split('\n').map(line => '> ' + line), '');
      }
    }
  }
  return out.join('\n');
}

// ---------- Events ----------

for (const [key, label] of [['figure', 'With figures'], ...Object.entries(statuses), ['decision', 'Decision needed']]) {
  const chip = button(undefined, 'chip', () => {
    statusFilter = statusFilter === key ? null : key;
    render();
  });
  chip.dataset.status = key;
  chip.append(node('span', label), node('span', '0', 'count'));
  $('#chips').append(chip);
}
quick.elements.status.append(...Object.entries(statuses).map(([value, label]) => new Option(label, value)));
for (const [key, label] of Object.entries(subjects)) {
  form.elements.subject.append(new Option(label, key));
  if (key) $('#subject-filter').append(new Option(label, key));
}
$('#subject-filter').addEventListener('change', render);
$('#group-by').value = load('striatum-board-group') || 'pillar';
$('#group-by').addEventListener('change', () => { save('striatum-board-group', $('#group-by').value); render(); });
$('#dependency-picker').addEventListener('change', event => {
  if (!event.target.value) return;
  form.elements.depends_on.value = [...new Set([...lines(form.elements.depends_on.value), event.target.value])].join('\n');
  event.target.value = '';
  dirty = true;
});
$('#sort').value = sortKey;
$('#author').value = load('striatum-board-author') || 'Theo';

$('#author').addEventListener('change', () => save('striatum-board-author', author()));
$('#search').addEventListener('input', render);
$('#search').addEventListener('keydown', event => {
  if (event.key !== 'Escape' || !event.target.value) return;
  event.target.value = '';
  render();
});
$('#sort').addEventListener('change', event => {
  sortKey = event.target.value;
  listSort = null;
  save('striatum-board-sort', sortKey);
  render();
});
document.querySelectorAll('[data-layout]').forEach(toggle => toggle.addEventListener('click', () => {
  layout = toggle.dataset.layout;
  save('striatum-board-layout', layout);
  render();
}));
$('#views').addEventListener('click', event => {
  const chosen = event.target.closest('button');
  if (!chosen) return;
  view = chosen.dataset.view;
  statusFilter = null;
  $('#subject-filter').value = '';
  for (const other of document.querySelectorAll('#views button')) {
    other.classList.toggle('selected', other === chosen);
    if (other === chosen) other.setAttribute('aria-current', 'page'); else other.removeAttribute('aria-current');
  }
  $('#view-title').textContent = viewTitles[view];
  render();
});
$('#mark-seen').addEventListener('click', () => {
  baseline = new Date(Math.max(time(baseline), ...items.map(item => time(item.updated_at)))).toISOString();
  save('striatum-board-baseline', baseline);
  render();
  toast('All cards marked as seen');
});
$('#board').addEventListener('click', openFromClick);
$('#list').addEventListener('click', event => {
  const header = event.target.closest('th button');
  if (!header) return openFromClick(event);
  const key = header.dataset.sort, firstDir = key === 'updated' || key === 'comments' ? -1 : 1;
  listSort = {key, dir: listSort?.key === key ? -listSort.dir : firstDir};
  render();
  $(`#list th button[data-sort="${key}"]`).focus();
});
$('#add').addEventListener('click', () => openItem());
$('#refresh').addEventListener('click', refresh);
$('#export').addEventListener('click', async () => {
  try {
    download(`striatum-board-${today()}.json`, JSON.stringify(await api('export'), null, 2), 'application/json');
  } catch (err) {
    error('#error', err.message);
  }
});
$('#export-md').addEventListener('click', () => {
  download(`striatum-board-${today()}.md`, markdown(visibleItems().shown), 'text/markdown');
});

$('#edit').addEventListener('click', () => {
  startEdit();
  form.elements.title.focus();
});
$('#copy-link').addEventListener('click', () => {
  copyText(location.origin + location.pathname + '#item/' + encodeURIComponent(current.id), 'Link copied');
});
$('#close').addEventListener('click', () => closeDialog());
dialog.addEventListener('cancel', event => {
  event.preventDefault();
  closeDialog();
});
dialog.addEventListener('close', () => {
  const id = current?.id;
  current = null;
  if (location.hash) history.replaceState(null, '', location.pathname + location.search);
  if (!focusCard(id)) $('#add').focus();
  refresh();
});
$('#tab-discussion').addEventListener('click', () => showTab('discussion'));
$('#tab-history').addEventListener('click', () => showTab('history'));

quick.elements.status.addEventListener('change', () => {
  const value = quick.elements.status.value, resuming = current.status === 'parked' && value !== 'parked';
  showResume(resuming);
  if (resuming) quick.elements.resume_reason.focus();
  else if (value !== current.status) quickSave();
});
quick.addEventListener('submit', event => {
  event.preventDefault();
  quickSave();
});

form.addEventListener('input', () => { dirty = true; });
form.elements.status.addEventListener('change', resumeVisibility);
$('#cancel').addEventListener('click', () => {
  if (dirty && !confirm('Discard your unsaved changes?')) return;
  dirty = false;
  if (!current) return closeDialog();
  error('#save-error');
  clearConflicts();
  renderRead();
  setMode('read');
  $('#edit').focus();
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  error('#save-error');
  const data = Object.fromEntries(new FormData(form)), isNew = !current;
  data.author = author();
  data.depends_on = lines(data.depends_on);
  if (!data.resume_reason) delete data.resume_reason;
  if (!isNew) data.version = current.version;
  lockForms(true);
  try {
    current = await api(isNew ? 'items' : 'items/' + encodeURIComponent(current.id), isNew ? 'POST' : 'PATCH', data);
    dirty = false;
    base = null;
    clearConflicts();
    markSeen(current);
    if (isNew) history.pushState(null, '', '#item/' + encodeURIComponent(current.id));
    renderRead();
    renderComments();
    setMode('read');
    toast('Saved');
    if (!$('#panel-history').hidden) loadHistory();
    refresh();
  } catch (err) {
    if (err.status === 409 && !isNew) await merge();
    else error('#save-error', err.message);
  } finally {
    lockForms(false);
  }
  if (mode === 'read') $('#edit').focus();
});

$('#comment-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!current) return;
  error('#comment-error');
  const data = Object.fromEntries(new FormData(event.target));
  data.author = author();
  lockForms(true);
  try {
    const posted = await api('items/' + encodeURIComponent(current.id) + '/comments', 'POST', data);
    if (posted.version === current.version + 1) {
      current.version = posted.version;
      current.updated_at = posted.updated_at;
      markSeen(current);
      renderMeta();
    }
    current.comments = posted.comments;
    renderComments();
    event.target.reset();
    toast('Contribution added');
    refresh();
  } catch (err) {
    error('#comment-error', err.message);
  } finally {
    lockForms(false);
  }
});

window.addEventListener('beforeunload', event => {
  if (!dialog.open || !(writing || hasDraft())) return;
  event.preventDefault();
  event.returnValue = '';
});
window.addEventListener('hashchange', route);
document.addEventListener('keydown', event => {
  if (dialog.open || event.metaKey || event.ctrlKey || event.altKey
    || event.target.closest?.('input, textarea, select, [contenteditable]')) return;
  if (event.key === '/') {
    event.preventDefault();
    $('#search').focus();
  } else if (event.key === 'n') {
    event.preventDefault();
    openItem();
  }
});
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') refresh();
});

refresh().then(route);
setInterval(() => { if (document.visibilityState === 'visible') refresh(); }, 30000);
