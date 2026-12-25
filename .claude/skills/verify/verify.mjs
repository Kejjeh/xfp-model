// Opens every page of the published site - the files in docs/, unmodified, with
// their committed data - in jsdom, and uses each one the way a person would.
//
//   node .claude/skills/verify/verify.mjs                 all six pages in parallel, about 20 s
//   node .claude/skills/verify/verify.mjs index.html      one page
//
// Offline: every script a page asks for comes from docs/ or from the same version
// of the library on disk, and any other address fails the run. jsdom has no layout
// engine, so nothing here sees CSS, drawn charts or scrolling.
// Exit 0 all passed, 1 a check failed, 2 a library is missing.
//
// WANT holds the answers. They were read out of the committed data with a separate
// tool, and the sums done by hand. Never paste in what a page printed. The site is
// frozen; if the data is ever refreshed, read them out again.
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const DOCS = join(ROOT, 'docs');
const CACHE = process.env.XFP_VERIFY_DEPS || join(homedir(), '.cache', 'xfp-model-verify');
const HOST = 'http://localhost:8765/xfp-model/';
const LIBS = {     // the exact addresses the pages use -> the same version from npm
  'https://cdnjs.cloudflare.com/ajax/libs/react/18.3.1/umd/react.production.min.js': 'react/umd/react.production.min.js',
  'https://cdnjs.cloudflare.com/ajax/libs/react-dom/18.3.1/umd/react-dom.production.min.js': 'react-dom/umd/react-dom.production.min.js',
  'https://cdnjs.cloudflare.com/ajax/libs/babel-standalone/7.23.5/babel.min.js': '@babel/standalone/babel.min.js',
};
const PLOTLY = 'https://cdn.plot.ly/plotly-2.35.2.min.js';

const WANT = {
  // XFP_PROJECTIONS in index.html
  pitchers: 376, mine: 16, eliteK: 17,
  byProjected: 'Misiorowski, Jacob|Sale, Chris|Cease, Dylan',     // 124.1, 109.0, 107.8
  byStrikeouts: 'Misiorowski, Jacob|Pivetta, Nick|Cease, Dylan',  // 38.1%, 36.4%, 33.1%
  noTrend: 194,
  // XFP_DECISION, the same payload as in xfp_board.html: 81.6 - 36.1 = 45.5 and 61.5 - 36.8 = 24.7
  swaps: ['Tanner Scott|Erik Tolman|RP|+45.5|—|+45.5|STRONG', 'Jacob Latz|Logan VanWey|RP|+24.7|—|+24.7|MODEST'],
  // Imanaga 35 and 22 for Rodon 38 and 24: +3 and +2. The week is +4.2 in the pair table.
  ros: '+3', week: '+4.2', po: '+2',
  slowest: 'Joey Wentz', fastest: 'Eury Perez',                   // rates 4.6 and 14.8 on the SP board
  // 40.6 + 746.6 = 787.2, 90.0 + 618.0 = 708.0, 40.6 - 90.0 = -49.4
  matchup: /New York Ligers 40\.6 \+ 746\.6 projected rest → 787\.2.*90\.0 \+ 618\.0 projected rest → 708\.0.*Current gap: -49\.4/,
  cards: 654, firstCard: 'Hunter Goodman', secondCard: 'Luis García Jr.', lastCard: 'Josh Walker',
  // player_profiles_data.js
  profiles: '4958 hitter-years · 2062 SP-years · 2470 RP-years · years 2015–2026',
  skubal: 669373, skubalOverall: '75',
};
/** Faults already in the published pages. They are printed and do not fail the run. */
const KNOWN = {
  sample: 'Team Audit: suggested free agents read "undefined PA", because their data has no sample size',
  trend: `Pitchers: Trend reads NaN for the ${WANT.noTrend} pitchers who have none`,
  byName: 'links written as ?name= open no profile, because player_profiles.html reads only ?player=',
  gone: 'triangulate.html links to 4 players who have no profile',
  verdict: 'the "verdict" link of a player with no card opens the first card, someone else\'s',
};

const only = process.argv[2];
const pages = readdirSync(DOCS).filter((f) => f.endsWith('.html'));
if (only && !pages.includes(only)) { console.error(`No docs/${only}. Pages: ${pages.join(', ')}`); process.exit(1); }
const absent = ['jsdom', 'react', 'react-dom', '@babel/standalone'].filter((m) => !existsSync(join(CACHE, 'node_modules', m)));
if (absent.length) {
  console.error(`Missing: ${absent.join(', ')}. They stay outside the repo:\n  npm install --prefix "${CACHE}" jsdom@31 react@18.3.1 react-dom@18.3.1 @babel/standalone@7.23.5`);
  process.exit(2);
}

/* ---------- all pages: one process each ---------- */
if (!only) {
  const started = Date.now();
  const results = await Promise.all(pages.map((page) => new Promise((resolve) => {
    let out = '';
    const child = spawn(process.execPath, [fileURLToPath(import.meta.url), page]);
    child.stdout.on('data', (b) => { out += b; });
    child.stderr.on('data', (b) => { out += b; });
    child.on('close', (code) => resolve({ code, out }));
  })));
  for (const { out } of results) process.stdout.write(out);
  const bad = results.filter((r) => r.code !== 0).length;
  const count = (word) => results.reduce((n, r) => n + r.out.split('\n').filter((l) => l.startsWith(`  ${word} `)).length, 0);
  console.log(`\n${count('ok')} passed, ${count('FAIL')} failed, ${count('known')} known faults, ${Math.round((Date.now() - started) / 1000)} s`);
  console.log(bad ? `VERIFY FAILED (${bad} of ${pages.length} pages)` : 'VERIFY PASSED');
  process.exit(bad ? 1 : 0);
}

/* ---------- one page ---------- */
const { JSDOM, VirtualConsole, requestInterceptor } = createRequire(join(CACHE, 'x.js'))('jsdom');
process.exitCode = 1;       // until the last line says otherwise: a run that dies early has not passed

const problems = [], unknown = new Set();
let failed = 0;
const check = (name, ok, got) => {
  if (!ok) failed += 1;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${name}${ok || got === undefined ? '' : `\n          got: ${String(got).slice(0, 400)}`}`);
};
const known = (fault, still) => console.log(still ? `  known ${fault}` : `  fixed (take it out of KNOWN and check for it instead): ${fault}`);
process.on('unhandledRejection', (e) => problems.push(`unhandled rejection: ${e?.message || e}`));

async function open(page, at = '') {
  const vc = new VirtualConsole();
  for (const level of ['error', 'warn']) {
    vc.on(level, (...a) => { if (!/in-browser Babel transformer/.test(a.join(' '))) problems.push(`console.${level}: ${a.join(' ')}`); });
  }
  vc.on('jsdomError', (e) => { if (!/^Not implemented/.test(e.message)) problems.push(`page error: ${e.message}`); });
  const charts = {};
  const serve = (request) => {
    const url = request.url.split('?')[0];
    if (LIBS[url]) return new Response(readFileSync(join(CACHE, 'node_modules', LIBS[url])));
    if (url === PLOTLY || url.startsWith('https://fonts.googleapis.com/')) return new Response('');
    const file = url.startsWith(HOST) ? url.slice(HOST.length) : '';
    if (file && existsSync(join(DOCS, file))) return new Response(readFileSync(join(DOCS, file)));
    unknown.add(request.url);
    return new Response('', { status: 404 });
  };
  const dom = new JSDOM(readFileSync(join(DOCS, page), 'utf8'), {
    url: HOST + page + at, runScripts: 'dangerously', pretendToBeVisual: true, virtualConsole: vc,
    resources: { interceptors: [requestInterceptor(serve)] },
    beforeParse(w) {
      // What a browser has and jsdom does not.
      Object.defineProperty(w.HTMLElement.prototype, 'innerText', { get() { return this.textContent; }, set(v) { this.textContent = v; } });
      w.Element.prototype.scrollIntoView = () => {};
      w.scrollTo = () => {};
      // Plotly needs a layout engine to draw, so a stand-in keeps what each chart was given.
      const draw = (where, traces) => {
        const el = typeof where === 'string' ? w.document.getElementById(where) : where;
        charts[el.id] = traces;
        el.on = () => {};
        return Promise.resolve(el);
      };
      w.Plotly = { newPlot: draw, react: draw, relayout: async () => {}, restyle: async () => {}, purge() {}, Plots: { resize() {} } };
    },
  });
  const w = dom.window, d = w.document;
  if (d.readyState !== 'complete') await new Promise((r) => w.addEventListener('load', r));
  const tidy = (el) => (el?.textContent || '').replace(/\s+/g, ' ').trim();
  const p = {
    w, d, charts, tidy,
    $: (s) => d.querySelector(s),
    $$: (s) => [...d.querySelectorAll(s)],
    text: (s) => tidy(d.querySelector(s)),
    named: (kind, words) => [...d.querySelectorAll(kind)].find((e) => tidy(e) === words),
    async click(el) {
      if (!el) throw new Error('nothing to click');
      el.dispatchEvent(new w.MouseEvent('click', { bubbles: true, cancelable: true }));
      await p.pause();
    },
    async fill(el, value) {
      if (!el) throw new Error('nothing to fill');
      const kind = el.localName === 'select' ? w.HTMLSelectElement : w.HTMLInputElement;
      Object.getOwnPropertyDescriptor(kind.prototype, 'value').set.call(el, value);     // past React's own setter
      el.dispatchEvent(new w.Event('input', { bubbles: true }));
      el.dispatchEvent(new w.Event('change', { bubbles: true }));
      await p.pause();
    },
    /** Picks the option that starts with these words. */
    pick(el, words) {
      const option = [...(el?.options || [])].find((o) => tidy(o).startsWith(words));
      if (!option) throw new Error(`no option "${words}"`);
      return p.fill(el, option.value);
    },
    pause: (ms = 20) => new Promise((r) => setTimeout(r, ms)),
    async until(fn, ms = 8000) { const end = Date.now() + ms; while (Date.now() < end && !fn()) await p.pause(); return fn(); },
  };
  return p;
}

const NONSENSE = /\bundefined\b|\[object |\bNaN\b/;
const around = (t) => t.match(/.{0,40}(undefined|\[object |NaN).{0,40}/)?.[0];
/** What a reader sees, without the scripts and styles that sit in the body. */
const visible = (p) => [...p.d.body.querySelectorAll('*')].filter((e) => !['script', 'style'].includes(e.localName))
  .map((e) => [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.data).join(' ')).join(' ').replace(/\s+/g, ' ');

/** The last checks on every page. */
async function finish(p) {
  await p.click(p.$('[onclick*="__xfpToggleTheme"]') || p.named('button', 'Light'));
  check('the theme button switches to light and is remembered',
    p.d.documentElement.getAttribute('data-theme') === 'light' && p.w.localStorage.getItem('xfp_theme') === 'light', p.w.localStorage.getItem('xfp_theme'));
  const dead = p.$$('a[href]').map((a) => new URL(a.getAttribute('href'), HOST + only)).filter((u) => u.href.startsWith(HOST)).filter((u) => {
    const file = u.pathname.slice('/xfp-model/'.length);
    return !existsSync(join(DOCS, file)) || (file === only && u.hash && !p.d.getElementById(decodeURIComponent(u.hash.slice(1))));
  });
  check('every link to this site leads to a page or section that exists', !dead.length, dead.join(' '));
  const found = problems.splice(0);
  check('no page error, console error or warning', !found.length, found.slice(0, 4).join(' | '));
  p.w.close();
}

/** Everyone player_profiles.html can open: it indexes these three lists. */
function whoHasAProfile() {
  const file = readFileSync(join(DOCS, 'player_profiles_data.js'), 'utf8');
  const data = JSON.parse(file.slice(file.indexOf('{'), file.lastIndexOf('}') + 1));
  return new Set([...data.hitters.map((r) => r.batter), ...data.sps.map((r) => r.pitcher), ...data.rps.map((r) => r.pitcher)]);
}
const cardNames = (html) => [...html.matchAll(/<h2[^>]*>(.*?)<\/h2>/gs)].map((m) => m[1].replace(/<[^>]*>/g, '').trim());

const RUNS = {
  async 'index.html'() {
    const p = await open('index.html');
    await p.until(() => p.$('#root h1'));
    const root = () => p.text('#root');
    check('it opens on My Team', /New York Ligers/.test(root()) && root().length > 3000, root().slice(0, 200));
    const tab = (name) => p.click(p.named('span', name));
    for (const name of ['Team Audit', 'Hitters', 'Analysis', 'Advisory', 'Model Info', 'My Team', 'Pitchers']) {
      await tab(name);
      let t = root();
      if (name === 'Team Audit') { known(KNOWN.sample, t.includes('undefined PA')); t = t.replaceAll('undefined PA', ''); }
      if (name === 'Pitchers') {
        known(KNOWN.trend, p.$$('td[data-col="ipTrend"]').filter((c) => p.tidy(c) === 'NaN').length === WANT.noTrend);
        t = p.$$('#root th, #root td:not([data-col="ipTrend"])').map(p.tidy).join(' ');
      }
      check(`tab "${name}" draws, with no undefined or NaN`, t.length > 1500 && !NONSENSE.test(t), around(t) || `${t.length} characters`);
    }

    const names = (n) => p.$$('#root tbody tr td:nth-child(3) > span:first-child').slice(0, n).map((e) => e.textContent).join('|');
    const count = () => root().match(/(\d+) \/ (\d+) pitchers/)?.slice(1).join('/');
    const search = () => p.$('input[placeholder="search pitcher..."]');
    const all = `${WANT.pitchers}/${WANT.pitchers}`;
    check(`${WANT.pitchers} pitchers, most projected points first`, count() === all && names(3) === WANT.byProjected, `${count()} ${names(3)}`);
    await p.click(p.$('th[data-col="kPct"]'));
    check('clicking K% sorts by it', names(3) === WANT.byStrikeouts, names(3));
    await p.fill(search(), 'SKUBAL');
    check('search finds one pitcher, whatever the case', count() === `1/${WANT.pitchers}` && names(1) === 'Skubal, Tarik', `${count()} ${names(2)}`);
    await p.click(p.named('button', 'Reset'));
    await p.click(p.named('button', 'My Team'));
    check(`the roster filter shows ${WANT.mine} of mine`, count() === `${WANT.mine}/${WANT.pitchers}`, count());
    await p.click(p.named('button', 'Reset'));
    await p.fill(p.$$('#root select').find((s) => /Elite K/.test(s.textContent)), 'elite');
    check(`the elite strikeout filter leaves ${WANT.eliteK}`, count() === `${WANT.eliteK}/${WANT.pitchers}`, count());
    await p.click(p.named('button', 'Reset'));
    check('Reset brings everyone back', count() === all && search().value === '', count());
    await p.click(p.$('#root tbody tr td span'));
    check('the star pins a pitcher and is remembered', JSON.parse(p.w.localStorage.getItem('xfp_favorites')).length === 1, p.w.localStorage.getItem('xfp_favorites'));

    // The page's V11 numbers against the frozen record they came from.
    const [head, ...lines] = readFileSync(join(ROOT, 'data', 'outputs', 'xfp_v11_projections.csv'), 'utf8')
      .trim().split(/\r?\n/).map((l) => l.replace(/"[^"]*"/g, '').split(','));
    const record = new Map(lines.map((l) => [+l[0], +l[head.indexOf('xfp_v11')]]));
    const both = p.w.XFP_PROJECTIONS.filter((r) => r.xfpV11 != null && record.has(r.mlbId));
    const off = both.filter((r) => Math.abs(r.xfpV11 - record.get(r.mlbId)) > 0.0051);
    check('all 182 V11 numbers match data/outputs/xfp_v11_projections.csv', both.length === 182 && !off.length, `${both.length} compared, off: ${off.map((r) => r.name).join(' ')}`);

    await tab('Decision');
    const rows = p.$$('#root tbody tr').map((r) => [...r.cells].map(p.tidy).join('|'));
    check('the two recommended swaps read right', WANT.swaps.every((s) => rows.includes(s)), rows.slice(0, 3).join('  '));
    const [drop, add] = p.$$('#root select');
    await p.pick(drop, 'Shota Imanaga');
    await p.pick(add, 'Carlos Rodon');
    const out = root().match(/Drop Shota Imanaga → add Carlos Rodon.{0,60}/)?.[0] || '';
    check(`the simulator gives ${WANT.ros}, ${WANT.week}, ${WANT.po}`, out.includes(`ΔRoS ${WANT.ros}ΔWeek ${WANT.week}ΔPO ${WANT.po}`), out);
    await finish(p);
  },

  async 'xfp_board.html'() {
    const p = await open('xfp_board.html');
    const rows = p.$$('#dc-board .dc-table tbody tr').slice(0, 2).map((r) => [...r.cells].map(p.tidy).join('|'));
    check('the two recommended swaps read as they do on the main page', rows.join() === WANT.swaps.join(), rows.join('  '));
    const first = () => p.tidy(p.$('.dc-bucket.on tbody tr').cells[0]);
    const byRate = p.$('.dc-bucket.on th.dc-sort[data-col="rate"]');
    await p.click(byRate);
    check(`Rate sorts upward first: ${WANT.slowest}`, first().startsWith(WANT.slowest), first());
    await p.click(byRate);
    check(`then downward: ${WANT.fastest}`, first().startsWith(WANT.fastest), first());
    await p.click(p.named('.dc-tabs button', 'RP'));
    check('the RP tab shows relievers', p.$$('.dc-bucket.on').length === 1 && first().startsWith('Erik Tolman'), first());
    await p.click(p.named('.dc-axes button', 'Week'));
    check('the Week button changes the axis', p.$('#dc-board').dataset.axis === 'week' && p.text('.dc-axes .on') === 'Week', p.$('#dc-board').dataset.axis);
    await p.pick(p.$('.dc-sim-mine'), 'Shota Imanaga');
    await p.pick(p.$('.dc-sim-fa'), 'Carlos Rodon');
    const out = p.text('.dc-sim-out');
    check(`the simulator gives ${WANT.ros}, ${WANT.week}, ${WANT.po}`, out.includes(`ΔRoS ${WANT.ros} · ΔWeek ${WANT.week} · ΔPO ${WANT.po}`), out);
    const box = p.$('.colpick input');
    const column = box.getAttribute('data-lb').split('#')[0];
    box.checked = false;
    box.dispatchEvent(new p.w.Event('change', { bubbles: true }));
    const hidden = p.$$('th').filter((h) => h.style.display === 'none').map(p.tidy);
    check('unticking a column hides that column and is remembered', hidden.join() === column && Object.keys(p.w.localStorage).some((k) => k.startsWith('xfp_cols::')), `${column}: ${hidden.join()}`);
    check('nothing reads undefined or NaN', !NONSENSE.test(visible(p)), around(visible(p)));
    await finish(p);
  },

  async 'matchup.html'() {
    const p = await open('matchup.html');
    check('the score, the rest and the gap add up', WANT.matchup.test(p.text('body')), p.text('body').slice(0, 500));
    check('nothing reads undefined or NaN', !NONSENSE.test(visible(p)), around(visible(p)));
    const table = p.$$('table').find((t) => /Total RoS/.test(p.tidy(t.tHead)) && /Δ vs Avg/.test(p.tidy(t.tHead)));
    const totals = () => [...table.tBodies[0].rows].map((r) => parseFloat(p.tidy(r.cells[2])));
    const header = [...table.tHead.rows[0].cells][2];
    const teams = totals().length;
    await p.click(header);
    check('Power Rankings sort by Total RoS, and no team is lost', teams > 5 && totals().length === teams && totals().every((v, i, a) => !i || v >= a[i - 1]), totals().join(' '));
    await p.click(header);
    check('and back down on a second click', totals().every((v, i, a) => !i || v <= a[i - 1]), totals().join(' '));
    const roster = p.$('table[data-cols="roster"]');
    const extra = () => roster.querySelectorAll('tr.breakdown').length;
    const [n, total] = [extra(), roster.rows.length];
    await p.click(roster.querySelector('thead th'));
    check('sorting the roster keeps every breakdown row', n > 0 && extra() === n && roster.rows.length === total, `${n} -> ${extra()}`);
    await p.click(p.named('.toc button', 'Expand all'));
    check('Expand all opens every section', p.$$('details').every((d) => d.open));
    await p.click(p.named('.toc button', 'Collapse all'));
    check('and Collapse all shuts them', p.$$('details').every((d) => !d.open));
    const links = p.$$('a[href*="player_profiles.html?"]').map((a) => new URL(a.href).searchParams);
    const profiles = whoHasAProfile();
    const numbered = links.map((q) => q.get('player')).filter(Boolean);
    const gone = numbered.filter((id) => !profiles.has(+id));
    check('links by player number open a profile that exists', numbered.length > 0 && !gone.length, gone.join(' '));
    known(KNOWN.byName, links.some((q) => q.get('name')) && !readFileSync(join(DOCS, 'player_profiles.html'), 'utf8').includes("params.get('name')"));
    await finish(p);
  },

  async 'live_dashboard.html'() {
    const p = await open('live_dashboard.html');
    const t = visible(p);
    check('it is dated, so an old page reads as old', t.includes('Last refresh: 2026-09-01 22:47:52 ET') && p.d.title.includes('2026-09-02'), t.slice(0, 300));
    check('both teams are named, with a score each', /New York Ligers: \+0\.00 vs 2015 Draft First Round: \+0\.00/.test(t), t.slice(0, 300));
    check('nothing reads undefined or NaN', !NONSENSE.test(t), around(t));
    await finish(p);
  },

  async 'triangulate.html'() {
    let p = await open('triangulate.html');
    const card = () => p.text('.card.show h2');
    const key = (k) => p.d.dispatchEvent(new p.w.KeyboardEvent('keydown', { key: k, bubbles: true }));
    check(`${WANT.cards} players, one card at a time`, p.$$('.card').length === WANT.cards && p.$$('.card.show').length === 1 && card() === WANT.firstCard, `${p.$$('.card').length} ${card()}`);
    await p.click(p.$('#next'));
    check('Next moves on, and the counter follows', card() === WANT.secondCard && p.text('#pos').startsWith(`2 / ${WANT.cards}`), `${card()} ${p.text('#pos')}`);
    key('ArrowLeft'); key('ArrowLeft');
    check('the arrow keys wrap round to the last card', card() === WANT.lastCard, card());
    const cards = p.$$('.card h2').map(p.tidy);
    const list = p.$$('.rail button');
    const wrong = list.filter((b, i) => !p.tidy(b).startsWith(cards[i]));
    check('every name in the list sits at its own card', list.length === WANT.cards && !wrong.length, wrong.slice(0, 3).map(p.tidy).join(' '));
    await p.click(list[cards.indexOf('Tyler Glasnow')]);
    check('clicking a name shows him', card() === 'Tyler Glasnow', card());
    check('nothing reads undefined or NaN', !NONSENSE.test(visible(p)), around(visible(p)));
    const profiles = whoHasAProfile();
    const gone = new Set(p.$$('a[href*="?player="]').map((a) => +new URL(a.href).searchParams.get('player')).filter((id) => !profiles.has(id)));
    if (gone.size > 4) check('links to profiles open a player who exists', false, [...gone].join(' '));
    else known(KNOWN.gone, gone.size === 4);
    await finish(p);
    p = await open('triangulate.html', '#p=Tyler%20Glasnow');
    check('a link to a player opens on him', card() === 'Tyler Glasnow', card());
    p.w.close();
  },

  async 'player_profiles.html'() {
    const p = await open('player_profiles.html', `?player=${WANT.skubal}&tab=boom`);
    const name = () => p.text('#modal-bg.open .hero-name');
    const boom = () => p.$('.modal-tabs button[data-mtab="boom"]')?.classList.contains('active');
    await p.until(() => name() && boom());
    check('a link to a player opens his profile on the tab asked for', name().startsWith('Tarik Skubal') && boom(), `${name()} ${p.text('.modal-tabs .active')}`);
    check(`with his 2026 rating of ${WANT.skubalOverall}`, p.text('#modal-bg .hero-overall .val') === WANT.skubalOverall, p.text('#modal-bg .hero-overall'));
    const verdict = decodeURIComponent(p.$('#modal-bg a.tri-xlink').getAttribute('href').split('#p=')[1]);
    known(KNOWN.verdict, !cardNames(readFileSync(join(DOCS, 'triangulate.html'), 'utf8')).includes(verdict));
    check('the page says what it holds', p.text('#pp-meta').includes(WANT.profiles), p.text('#pp-meta'));
    await p.click(p.$('.modal-close'));
    check('the profile closes', !p.$('#modal-bg.open'));
    await p.fill(p.$('#search-input'), 'aaron jud');
    const hits = p.$$('#search-results .item[data-id]');
    check('search finds Aaron Judge from part of his name', hits.length === 1 && /Aaron Judge/.test(p.tidy(hits[0])), hits.map(p.tidy).join(' / '));
    await p.click(hits[0]);
    check('and opens him', name().startsWith('Aaron Judge'), name());
    const table = () => p.$$('#h-alltable tbody tr').map(p.tidy);
    await p.fill(p.$('#h-alltable-search'), 'judge');
    await p.until(() => table().length < 10);
    check('the hitters table filters by name', table().length > 0 && table().every((r) => /Judge/.test(r)), table().slice(0, 3).join(' / '));
    const filled = Object.values(p.charts).filter((traces) => traces?.some?.((x) => x.x?.length || x.y?.length));
    check('the charts were given data', filled.length >= 4, Object.keys(p.charts).join(' '));
    await finish(p);
  },
};

console.log(`\n${only}`);
if (RUNS[only]) {
  try { await RUNS[only](); } catch (e) { check('the run gets to the end', false, `${e?.message || e} | ${problems.splice(0, 3).join(' | ')}`); }
} else check('this page has a run in verify.mjs', false);
check('it asked for no address outside this list', !unknown.size, [...unknown].join(' '));
process.exit(failed ? 1 : 0);
