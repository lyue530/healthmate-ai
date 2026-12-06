'use strict';

const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '').replace(/[&<>'"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));
const symbols = {
  logo:'<path d="M3 12h4l3-6 3 12 3-6h5"/>',
  overview:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  trends:'<path d="M3 4v16h18M7 15l4-5 4 3 5-7"/>',
  insights:'<path d="M6 3h9l4 4v14H6zM14 3v5h5M9 12h7m-7 4h7"/>',
  evidence:'<path d="m12 3 9 5-9 5-9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  assistant:'<path d="M4 4h16v12h-9l-5 4v-4H4zM8 10h8"/>',
  globe:'<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
  database:'<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 6v12c0 2 4 3 8 3s8-1 8-3V6M4 12c0 2 4 3 8 3s8-1 8-3"/>',
  bolt:'<path d="m13 2-8 12h6l-1 8 9-12h-6z"/>',
  moon:'<path d="M20 15A8.5 8.5 0 0 1 9 4a8.5 8.5 0 1 0 11 11z"/>',
  leaf:'<path d="M5 16C2 7 11 4 21 4c0 10-4 18-12 15M5 20l9-9"/>',
};
const icon = (name) => '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24">' + symbols[name] + '</svg>';
const pages = ['overview','trends','insights','evidence','assistant'];
const scores = {
  fatigue:{min:1,max:5,icon:'logo'}, readiness:{min:0,max:10,icon:'bolt'},
  sleep_quality:{min:1,max:5,icon:'moon'}, stress:{min:1,max:5,icon:'leaf'},
};
const recorded = window.HEALTHMATE_RECORDED;
const daytime = 86400000;
const groups = {
  sleep:[['asleep','sleep_minutes','hours',60],['deep','deep_minutes','minutes'],['rem','rem_minutes','minutes'],['efficiency','sleep_efficiency','%']],
  activity:[['steps','steps',''],['active','very_active_minutes','minutes']],
  heart:[['resting','resting_hr','bpm'],['sleepHeart','sleep_rhr','bpm']],
  load:[['load','training_load','AU']],
  wellness:Object.keys(scores).map((key) => [key,key,'',1,scores[key].min,scores[key].max]),
};
const metricNames = {
  sleep_minutes:'asleep', sleep_efficiency:'efficiency', deep_minutes:'deep', rem_minutes:'rem',
  sleep_score:'sleepScore', sleep_rhr:'sleepHeart', very_active_minutes:'active',
  zone2_minutes:'zone2', zone3_minutes:'zone3', training_load:'load', resting_hr:'resting',
  resting_hr_trend:'heartTrend', acwr:'trainingRatio', days_since_training:'sinceTraining',
  days_since_report:'sinceReport',
};
const promptKeys = ['askSleep','askSteps','askHrv'];
const browserLanguages = {en:'en-US',zh:'zh-CN',es:'es-ES'};
let preferred = 'en';
try { preferred = localStorage.getItem('healthmate-language') || 'en'; } catch {}
const state = {
  lang: browserLanguages[preferred] ? preferred : 'en',
  page:'overview', people:[], current:null, period:28, cursor:27, group:'sleep',
  driver:'fatigue', kind:'daily', source:'daily', category:'all', search:'',
  selectedFact:'', chatScope:'', focusFact:false, draft:'', error:null, loading:true,
};
const sessions = new Map();
let controller;
const now = () => state.current;
const t = (key, values = {}) => {
  const translated = locale[key]?.[Object.keys(browserLanguages).indexOf(state.lang)] || locale[key]?.[0] || key;
  return translated.replace(/\{(\w+)\}/g, (_,k) => String(values[k] ?? ''));
};
const e = (key, values) => esc(t(key,values));
const iso = (date) => new Date(date + 'T00:00:00Z');
const formatDate = (date, short = false) => new Intl.DateTimeFormat(browserLanguages[state.lang],
  short ? {month:'short',day:'numeric',timeZone:'UTC'} : {dateStyle:'long',timeZone:'UTC'}).format(iso(date));
const numeric = (n, digits = 0) => Number.isFinite(n) ? new Intl.NumberFormat(browserLanguages[state.lang],
  {maximumFractionDigits:digits,minimumFractionDigits:digits}).format(n) : '—';
const unit = (name) => locale[name] ? t(name) : name;
function metricName(key) {
  const suffix = key.match(/_(last_night|yesterday|z|7d_report|7d|last_report|personal_mean)$/);
  const base = suffix ? key.slice(0,-suffix[0].length) : key;
  const translated = metricNames[base] || base;
  if (!locale[translated]) return '';
  const format = {z:'deviation','7d':'metricAverage','7d_report':'metricAverage',
    last_report:'metricLastReport',personal_mean:'metricPersonal'}[suffix?.[1]];
  return format ? t(format,{metric:t(translated)}) : t(translated);
}
const show = (value, units, digits = 0) => Number.isFinite(value) ? numeric(value,digits) + (units ? ' ' + unit(units) : '') : '—';
const trendValue = (row, info) => Number.isFinite(row?.[info[1]]) ? row[info[1]] / (info[3] || 1) : null;
const fail = (key,args) => ({key,args});
const errorText = (err) => t(err?.key || 'connection',err?.args);

async function api(path, {body,signal} = {}) {
  if (recorded) {
    const key = JSON.stringify(body ? ['POST',path,body] : ['GET',path]);
    if (Object.hasOwn(recorded,key)) return structuredClone(recorded[key]);
    throw fail(path === '/chat' ? 'offlineOnly' : 'offlineUnavailable');
  }
  let response;
  try {
    response = await fetch(path,body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal} : {signal});
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw fail('connection');
  }
  if (!response.ok) throw fail('requestError',{code:response.status});
  return response.json();
}

function selectOptions(element, values, selected) {
  element.replaceChildren(...values.map(([value,label]) => new Option(label,value)));
  element.value = selected;
  element.disabled = !values.length;
}
function selectedPerson() { return state.people.find((person) => person.pid === state.pid); }
function setPerson(pid) {
  state.pid = pid;
  state.date = selectedPerson().default_date;
  state.draft = '';
  loadContext();
}
function setDate(date) {
  if (!date) return;
  state.date = date;
  state.draft = '';
  loadContext();
}
function chrome() {
  document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : state.lang;
  document.querySelectorAll('[data-t]').forEach((el) => el.textContent = t(el.dataset.t));
  document.querySelectorAll('[data-label]').forEach((el) => el.setAttribute('aria-label',t(el.dataset.label)));
  $('language').value = state.lang;
  $('context-label').textContent = t(recorded ? 'preview' : 'live');
  $('study-label').textContent = t('study');
  $('nav').innerHTML = pages.map((page) => '<a class="nav-link" href="#' + page + '" aria-label="' + e(page) + '"' +
    (page === state.page ? ' aria-current="page"' : '') + '>' + icon(page) + '<span>' + e(page) + '</span></a>').join('');
  selectOptions($('participant'),state.people.map((p) => [p.pid,p.pid.toUpperCase()]),state.pid);
  const p = selectedPerson();
  const dates = p ? (p.forecast_dates || [p.default_date]) : [];
  selectOptions($('report-date'),[...dates].reverse().map((date) => [date,formatDate(date)]),state.date);
}
function status() {
  const box = $('status');
  box.hidden = !state.loading && !state.error;
  box.classList.toggle('error',Boolean(state.error));
  box.innerHTML = state.loading ? esc(t('loading')) : state.error ? esc(errorText(state.error)) + ' <button class="button secondary" data-retry>' + e('retry') + '</button>' : '';
}
async function start() {
  state.loading = true;
  state.error = null;
  status();
  try {
    state.people = await api('/participants');
    if (!state.people.length) throw fail('noPeople');
    setPerson(state.people.find((p) => p.pid === 'p05')?.pid || state.people[0].pid);
  } catch (err) {
    state.loading = false;
    state.error = err;
    render();
  }
}
async function loadContext() {
  controller?.abort();
  controller = new AbortController();
  const {signal} = controller, {pid,date} = state;
  const base = '/participants/' + encodeURIComponent(pid), query = encodeURIComponent(date);
  const key = pid + '/' + date;
  state.loading = true;
  state.error = null;
  state.current = null;
  state.source = 'daily';
  state.chatScope = '';
  state.selectedFact = '';
  state.focusFact = false;
  render();
  try {
    const [forecast,days,daily] = await Promise.all([
      api(base + '/forecast?date=' + query,{signal}), api(base + '/days?n=28&end=' + query,{signal}),
      api(base + '/evidence?kind=daily&date=' + query,{signal}),
    ]);
    if (signal.aborted) return;
    const history = sessions.get(key) || {messages:[],briefs:{},next:1};
    sessions.set(key,history);
    state.current = {pid,date,base,forecast:forecast.forecasts,days,packs:{daily},history,signal};
    state.cursor = state.period-1;
    state.loading = false;
    render();
    if (state.page === 'evidence' && state.source === 'weekly') getWeekly();
  } catch (err) {
    if (signal.aborted) return;
    state.error = err;
    state.loading = false;
    render();
  }
}
function navigate(page, updateLocation = true) {
  if (!pages.includes(page)) return;
  if (state.page === page) { render(); return; }
  const focusCitation = state.focusFact;
  state.page = page;
  if (updateLocation && location.hash !== '#' + page) history.pushState(null,'','#' + page);
  window.scrollTo({top:0});
  render();
  if (!focusCitation) $('main').focus({preventScroll:true});
}
function head(title,description,extra = '') {
  return '<header class="pagehead"><div><h1>' + e(title) + '</h1><p>' + e(description) + '</p></div>' + extra + '</header>';
}
function tabs(attribute, choices, selected, label) {
  return '<div class="seg" role="group" aria-label="' + e(label) + '">' + choices.map(([value,name]) =>
    '<button type="button" data-' + attribute + '="' + esc(value) + '" aria-pressed="' + (String(value) === String(selected)) + '">' + esc(name) + '</button>').join('') + '</div>';
}
function rangeRows(period = state.period) {
  const session = now(), lookup = new Map(session.days.map((day) => [day.date,day]));
  const end = iso(session.date).valueOf();
  return Array.from({length:period},(_,i) => {
    const date = new Date(end - (period-1-i)*daytime).toISOString().slice(0,10);
    return lookup.get(date) || {date};
  });
}
function ring(value,min,max,key) {
  const filled = Number.isFinite(value) ? Math.min(1,Math.max(0,(value-min)/(max-min))) : 0;
  return '<svg class="ring" viewBox="0 0 60 60" role="img" aria-label="' + e(key) + ' ' + numeric(value) + ' / ' + max +
    '"><circle cx="30" cy="30" r="24" fill="none" stroke="#c9d2c3" stroke-width="4"/>' +
    '<circle cx="30" cy="30" r="24" fill="none" stroke="#75934d" stroke-width="4" stroke-linecap="round" pathLength="100" stroke-dasharray="' +
    (filled*100) + ' 100" transform="rotate(-90 30 30)"/></svg>';
}
function linePath(values,x,y) {
  let pen = false, out = '';
  for (const [i,v] of values.entries()) {
    if (!Number.isFinite(v)) { pen = false; continue; }
    out += (pen ? 'L' : 'M') + x(i).toFixed(1) + ',' + y(v).toFixed(1);
    pen = true;
  }
  return out;
}
function mini(key) {
  const data = rangeRows(14).map((r) => r[key]), {min,max} = scores[key];
  const x = (i) => 3+i*194/13, y = (v) => 29-(v-min)*24/(max-min);
  const path = linePath(data,x,y);
  return '<svg class="mini-line" role="img" aria-label="' + e('reportTrail') + '" viewBox="0 0 200 33" preserveAspectRatio="none">' +
    '<path d="M3 30H197" stroke="#c1cbc9"/><path d="' + path + '" stroke="#496e76" stroke-width="1.6" fill="none" vector-effect="non-scaling-stroke"/>' +
    data.map((v,i) => Number.isFinite(v) ? '<circle cx="' + x(i) + '" cy="' + y(v) + '" r="1.8" fill="#496e76"/>' : '').join('') + '</svg>';
}
function scalePosition(value,{min,max}) {
  return Math.min(100,Math.max(0,(value-min)*100/(max-min)));
}
function scoreCard(key) {
  const m = scores[key], p = now().forecast[key] || {};
  const score = '<div><p class="score-main"><strong>' + numeric(p.prediction_rounded) + '</strong><small>/ ' + m.max + '</small></p><p class="meaning">' + e('forecast') + ' · ' + e(key + 'Meaning') + '</p></div>';
  let visual = '';
  if (key === 'sleep_quality') visual = mini(key);
  if (key === 'stress' && Number.isFinite(p.recent_average) && Number.isFinite(p.prediction_rounded)) {
    visual = '<div class="compare-track" aria-hidden="true"><span style="left:' + scalePosition(p.recent_average,m) +
      '%"></span><b style="left:' + scalePosition(p.prediction_rounded,m) + '%"></b></div>';
  }
  return '<article class="card tile-' + key + '"><div class="card-top"><h3>' + e(key) + '</h3><span class="card-icon">' +
    icon(m.icon) + '</span></div>' + (key === 'readiness' ? '<div class="ring-body">' + ring(p.prediction_rounded,m.min,m.max,key) + score + '</div>' : score) +
    visual + '<div class="compare"><span>' + e('actual') + ' <b>' + numeric(p.actual) + '</b></span><span>' +
    e('average') + ' <b>' + numeric(p.recent_average,1) + '</b></span></div></article>';
}
function contours() {
  const path = 'M-86 334C25 395 134 286 250 335C393 395 462 317 571 319C677 322 735 459 856 425C967 394 973 226 1085 236C1218 249 1230 108 1305 51';
  return '<svg class="contours" viewBox="0 0 1100 530" preserveAspectRatio="xMidYMid slice" aria-hidden="true">' +
    Array.from({length:16},(_,i) => '<path d="' + path + '" transform="translate(' + (-i*12) + ',' + (-i*15) +
      ')" fill="none" stroke="currentColor" stroke-width="1.05"/>').join('') + '</svg>';
}
function wearableSummary() {
  const s = now(), night = s.days.find((row) => row.date === s.date);
  const prev = new Date(iso(s.date).valueOf()-daytime).toISOString().slice(0,10);
  const day = s.days.find((row) => row.date === prev);
  const entries = [
    ['asleep',trendValue(night,groups.sleep[0]),'hours','lastNight',1],
    ['deep',night?.deep_minutes,'minutes','lastNight',0],
    ['rem',night?.rem_minutes,'minutes','lastNight',0],
    ['efficiency',night?.sleep_efficiency,'%','lastNight',0],
    ['steps',day?.steps,'','priorDay',0],['active',day?.very_active_minutes,'minutes','priorDay',0],
    ['resting',day?.resting_hr,'bpm','priorDay',0],['load',day?.training_load,'AU','priorDay',0],
  ];
  return '<section class="card wearables"><h2>' + e('wearables') + '</h2><div class="wearable-grid">' +
    entries.map(([key,v,u,when,digits]) => '<div class="wearable"><span>' + e(key) + '</span><strong>' + numeric(v,digits) +
      (u && Number.isFinite(v) ? ' <small class="unit">' + esc(unit(u)) + '</small>' : '') + '</strong><span>' + e(when) + '</span></div>').join('') + '</div></section>';
}
function driverList() {
  const options = Object.keys(scores).map((key) => '<option value="' + key + '"' + (state.driver === key ? ' selected' : '') + '>' + e(key) + '</option>').join('');
  const entries = Object.entries(now().forecast[state.driver]?.top_contributions || {});
  const largest = Math.max(0.0001,...entries.map(([,v]) => Math.abs(v.contribution)));
  return '<section class="card drivers"><div class="card-top"><h2>' + e('drivers') + '</h2><select class="field" id="driver" aria-label="' + e('driverMetric') + '">' + options +
    '</select></div><p class="desc">' + e('driversNote') + '</p><div class="driver-list">' + (entries.length ?
      entries.slice(0,4).map(([key,info]) => {
        const v = info.contribution, width = Math.abs(v)*50/largest;
        const description = [info.window,show(info.value,info.unit,1)].filter(Boolean).join(' · ');
        const label = state.lang === 'en' ? info.label : metricName(key) || info.label;
        return '<div class="driver"><span class="driver-label" title="' + esc(description) + '">' + esc(label || key.replaceAll('_',' ')) +
          '</span><span class="bar" aria-hidden="true"><i' + (v < 0 ? ' class="negative"' : '') + ' style="left:' +
          (v < 0 ? 50-width : 50) + '%;width:' + width + '%"></i></span><b>' + (v > 0 ? '+' : '') + numeric(v,2) + '</b></div>';
      }).join('') : '<p class="empty">' + e('noData') + '</p>') + '</div></section>';
}
function overview() {
  const s = now(), last = s.days.find((row) => row.date === s.date);
  const formatScore = (key) => Number.isFinite(s.forecast[key]?.prediction_rounded)
    ? numeric(s.forecast[key].prediction_rounded) + '/' + scores[key].max : t('missing');
  const sleep = trendValue(last,groups.sleep[0]);
  const summary = e('summaryLine',{fatigue:formatScore('fatigue'),readiness:formatScore('readiness'),
    sleep:Number.isFinite(sleep) ? numeric(sleep,1) + '\u00a0' + unit('hours') : t('missing')});
  return '<section class="hero">' + contours() + '<div><p class="kicker">' + esc(formatDate(s.date)) + '</p><h1>' + e('morning') + '</h1>' +
    '<p class="hero-summary">' + e('morningNote') + '</p></div><div class="hero-side"><p class="kicker">' + e('summary') +
    '</p><p>' + summary + '</p><a href="#insights" data-open-daily class="link-button">' + e('openBrief') + '</a></div></section>' +
    '<div class="board">' + Object.keys(scores).map(scoreCard).join('') + wearableSummary() + driverList() + '</div>';
}

function trends() {
  const group = groups[state.group], graphs = group.map(([key,,u],i) => {
    const major = state.group === 'sleep' && i === 0;
    return '<article class="card' + (major ? ' major' : '') + '"><div class="card-top"><div><h2>' + e(key) + '</h2>' +
      (major ? '<p class="desc">' + e('sleepNote') + '</p>' : '') + '</div><p class="chart-value" id="value-' + i + '"></p></div>' +
      '<svg class="plot" data-plot="' + i + '" role="img" aria-label="' + e(key) + (u ? ', ' + esc(unit(u)) : '') + '"></svg></article>';
  }).join('');
  return head('trends','trendsIntro',tabs('range',[7,14,28].map((n) => [n,t('days',{n})]),state.period,'period')) +
    '<div class="toolbar">' + tabs('group',Object.keys(groups).map((key) => [key,t(key)]),state.group,'categories') + '</div>' +
    '<div class="chart-range"><label for="scrub">' + e('inspect') + '</label><input id="scrub" type="range" min="0" max="' + (state.period-1) +
    '" value="' + state.cursor + '"><b id="inspect-date"></b></div><div class="chartgrid' + (state.group === 'sleep' ? ' sleep-grid' : '') + '">' + graphs + '</div>';
}
function renderPlots() {
  if (state.page !== 'trends' || !now() || !$('scrub')) return;
  const rows = rangeRows(), chosen = rows[state.cursor];
  $('scrub').value = state.cursor;
  $('scrub').setAttribute('aria-valuetext',formatDate(chosen.date));
  $('inspect-date').textContent = formatDate(chosen.date);
  document.querySelectorAll('[data-plot]').forEach((svg) => {
    const i = Number(svg.dataset.plot), spec = groups[state.group][i];
    const [, , units, , fixedMin, fixedMax] = spec;
    const values = rows.map((r) => trendValue(r,spec)), present = values.filter(Number.isFinite);
    const topValue = fixedMax ?? Math.max(units === '%' ? 100 : 1,...present);
    const step = Math.pow(10,Math.floor(Math.log10(topValue))) / 2;
    const max = fixedMax ?? Math.ceil(topValue/step)*step, min = fixedMin ?? 0;
    const width = Math.max(200,svg.clientWidth), height = svg.clientHeight || 170;
    const left = 48, right = width-14, top = 12, bottom = height-24;
    const x = (j) => left+j*(right-left)/(rows.length-1);
    const y = (v) => bottom-(v-min)*(bottom-top)/(max-min);
    const colour = state.group === 'sleep' || state.group === 'heart' ? '#496e76' : state.group === 'load' ? '#466264' : '#42624a';
    const tickDigits = Number.isInteger((max-min)/4) ? 0 : (max-min < 1 ? 2 : 1);
    const grid = [0,.25,.5,.75,1].map((f) => {
      const v = min+(max-min)*f;
      return '<path d="M' + left + ' ' + y(v) + 'H' + right + '" stroke="#dcdacf"/><text x="' + (left-6) + '" y="' + (y(v)+4) +
        '" text-anchor="end">' + numeric(v,tickDigits) + '</text>';
    }).join('');
    const path = linePath(values,x,y);
    const points = values.map((v,j) => Number.isFinite(v) ? '<circle cx="' + x(j) + '" cy="' + y(v) +
      '" r="' + (j === state.cursor ? '5' : '2.7') + '" fill="' + (j === state.cursor ? '#fffefa' : colour) + '" stroke="' + colour + '" stroke-width="1.5"/>' : '').join('');
    const dates = [0,Math.floor((rows.length-1)/2),rows.length-1].map((j,n) => '<text x="' + x(j) + '" y="' +
      (height-4) + '" text-anchor="' + ['start','middle','end'][n] + '">' + esc(formatDate(rows[j].date,true)) + '</text>').join('');
    const selected = x(state.cursor);
    svg.setAttribute('viewBox','0 0 ' + width + ' ' + height);
    svg.innerHTML = grid + '<path d="M' + selected + ' ' + top + 'V' + bottom + '" stroke="#75877b" stroke-dasharray="4 4"/>' +
      '<path d="' + path + '" fill="none" stroke="' + colour + '" stroke-width="2"/>' + points + dates +
      (path ? '' : '<text x="' + width/2 + '" y="' + height/2 + '" text-anchor="middle">' + e('noData') + '</text>');
    const digits = units === 'hours' ? 1 : 0;
    $('value-' + i).innerHTML = '<b>' + numeric(values[state.cursor],digits) + '</b>' +
      (Number.isFinite(values[state.cursor]) && units ? ' ' + esc(unit(units)) : '');
  });
}

function claimList(claims,source,message = '',rejected = false) {
  return '<ul class="claim-list">' + claims.map((claim) => {
    const body = '<span lang="en">' + esc(claim.text) + '</span>';
    const text = rejected ? '<del>' + body + '</del><small>' + (claim.reasons || []).map((reason) => {
      const code = reason.split(':')[0];
      return locale[code] ? e(code) : esc(reason);
    }).join(' · ') + '</small>' : body;
    const refs = (claim.evidence || []).map((id) => '<button type="button" class="chip" data-citation="' + esc(id) +
      '" data-origin="' + esc(source) + '" data-message="' + esc(message) + '" aria-label="' + e('sourceFact',{id}) + '">' + esc(id) + '</button>').join('');
    return '<li class="claim' + (rejected ? ' rejected' : '') + '"><div>' + text + '</div><div class="refs">' + refs + '</div></li>';
  }).join('') + '</ul>';
}
function loading(key) { return '<p class="loading-line" role="status">' + e(key) + '</p>'; }
function noticeError(err) { return '<p class="text-status error" role="alert">' + esc(errorText(err)) + '</p>'; }
function insights() {
  const history = now().history, value = history.briefs[state.kind], pending = history.briefPending === state.kind;
  const title = value?.mode === 'template' && state.kind === 'previsit' ? 'previsitEvidence' : state.kind;
  let content = '<p class="empty">' + e('briefEmpty') + '</p>';
  if (value) {
    const claims = value.claims.filter((c) => c.ok), rejected = [...(value.rejected || []),...value.claims.filter((c) => !c.ok)];
    const origin = state.kind === 'weekly' ? 'weekly' : 'daily';
    const stats = [['checked',claims.length],['repaired',value.stats.repaired],['rejected',rejected.length],['fallbacks',value.stats.template_fallbacks]];
    content = '<p class="kicker" style="margin:10px 0 8px">' + e(value.mode === 'template' ? 'template' : 'verified') + '</p>' +
      (claims.length ? claimList(claims,origin) : '<p class="empty">' + e('noClaims') + '</p>') +
      '<details class="verification"><summary>' + e('verification') + '</summary><p class="desc">' +
      stats.map(([key,n]) => e(key,{n:numeric(n)})).join(' · ') + '</p>' +
      (rejected.length ? claimList(rejected,origin,'',true) : '') + '</details>';
  }
  return head('insights','insightIntro') + '<div class="insight-grid"><section class="card insight-main"><div class="toolbar">' +
    tabs('kind',['daily','weekly','previsit'].map((key) => [key,t(key)]),state.kind,'readingTypes') +
    '<button type="button" class="button" data-generate ' + (history.briefPending ? 'disabled' : '') + '>' + icon('insights') + e('generate') +
    '</button></div><h2>' + e(title) + '</h2>' + (pending ? loading('generating') : '') + content +
    (history.briefError?.kind === state.kind ? noticeError(history.briefError.err) : '') +
    '</section><aside class="card side-note"><h2>' + e('originals') + '</h2><p>' + e('languageNote') + '</p></aside></div>';
}
async function generateBrief() {
  const session = now(), history = session.history, kind = state.kind;
  if (history.briefPending) return;
  history.briefPending = kind;
  history.briefError = null;
  renderPage();
  try {
    const result = await api('/brief',{body:{pid:session.pid,date:session.date,kind}});
    history.briefs[kind] = result;
    session.packs[kind === 'weekly' ? 'weekly' : 'daily'] = result.evidence;
  } catch (err) {
    history.briefError = {kind,err};
  } finally {
    history.briefPending = '';
    if (now()?.history === history && state.page === 'insights') renderPage();
  }
}

function evidencePage() {
  const hasChat = now().history.messages.some((m) => m.result?.evidence?.length);
  const sources = [['daily',t('dailyPack')],['weekly',t('weeklyPack')]];
  if (hasChat) sources.push(['chat',t('chatPack')]);
  const choices = ['all','measurement','baseline','accuracy','driver','forecast','report'].map((key) =>
    '<option value="' + key + '"' + (state.category === key ? ' selected' : '') + '>' + e(key) + '</option>').join('');
  return head('evidence','evidenceIntro') + '<section class="card"><div class="library-tools">' +
    tabs('source',sources,state.source,'evidenceSources') + '<input id="search" type="search" value="' + esc(state.search) + '" aria-label="' +
    e('search') + '" placeholder="' + e('search') + '"><select class="field" id="category" aria-label="' +
    e('evidenceFilter') + '">' + choices + '</select></div><p class="count" id="fact-count" role="status"></p><ul class="library-list" id="fact-list"></ul></section>';
}
function factItems() {
  const {history,packs} = now();
  if (state.source !== 'chat') return packs[state.source]?.items || [];
  const messages = [...history.messages].reverse();
  const match = messages.find((m) => String(m.id) === state.chatScope) || messages.find((m) => m.result?.evidence?.length);
  return match?.result?.evidence || [];
}
function renderEvidence() {
  const session = now();
  if (state.page !== 'evidence' || !session || !$('fact-list')) return;
  const all = factItems(), query = state.search.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
  const items = all.filter((item) => {
    const matchCategory = state.category === 'all' || (state.category === 'baseline' ? Number.isFinite(item.baseline) :
      state.category === 'measurement' ? ['measurement','weekly'].includes(item.kind) : state.category === item.kind);
    const haystack = [item.id,item.label,item.text,item.window,item.metric,metricName(item.metric),
      item.kind,t(item.kind),item.baseline_window].join(' ').toLocaleLowerCase();
    return matchCategory && query.every((word) => haystack.includes(word));
  });
  const missing = state.selectedFact && !all.some((item) => item.id === state.selectedFact);
  let statusText = t('results',{n:numeric(items.length)});
  if (session.weeklyPending && state.source === 'weekly') statusText = t('loading');
  else if (session.weeklyError && state.source === 'weekly') statusText = errorText(session.weeklyError);
  else if (missing) statusText = t('noCitation');
  $('fact-count').textContent = statusText;
  $('fact-list').innerHTML = items.map((item) => {
    const kind = item.kind === 'weekly' ? 'measurement' : item.kind;
    const baseline = Number.isFinite(item.baseline) ? '<p>' + e('baseline') + ' · ' + esc(show(item.baseline,item.unit,Number.isInteger(item.baseline) ? 0 : 1)) + '</p>' : '';
    return '<li class="fact' + (state.selectedFact === item.id ? ' selected' : '') + '" tabindex="-1" data-fact="' + esc(item.id) +
      '"><div><span class="chip">' + esc(item.id) + '</span></div><div lang="en"><h3>' + esc(item.label) + '</h3><p>' + esc(item.text) +
      '</p></div><div class="fact-meta"><b>' + e(kind) + '</b><span lang="en">' + esc(item.window) + '</span>' + baseline + '</div></li>';
  }).join('') || (session.weeklyPending && state.source === 'weekly' ? '' : '<li class="empty">' + e('noMatches') + '</li>');
  if (state.focusFact) {
    const target = [...$('fact-list').children].find((el) => el.dataset.fact === state.selectedFact);
    if (target) {
      state.focusFact = false;
      target.focus({preventScroll:true});
      target.scrollIntoView({block:'nearest'});
    }
  }
}
async function getWeekly() {
  const session = now();
  if (!session || session.packs.weekly || session.weeklyPending) return;
  session.weeklyPending = true;
  session.weeklyError = null;
  renderEvidence();
  try {
    session.packs.weekly = await api(session.base + '/evidence?kind=weekly&date=' + encodeURIComponent(session.date),{signal:session.signal});
  } catch (err) {
    if (!session.signal.aborted) session.weeklyError = err;
  } finally {
    session.weeklyPending = false;
    if (now() === session) renderEvidence();
  }
}
function useCitation(button) {
  state.source = button.dataset.origin;
  state.chatScope = button.dataset.message;
  state.selectedFact = button.dataset.citation;
  state.focusFact = true;
  state.category = 'all';
  state.search = '';
  navigate('evidence');
  if (state.source === 'weekly') getWeekly();
}

function assistant() {
  const messages = now().history.messages;
  const entries = messages.map((entry) => {
    const heading = '<h3 lang="' + (entry.prompt ? esc(document.documentElement.lang) : 'en') + '">' + (entry.prompt ? e(entry.prompt) : esc(entry.question)) + '</h3>';
    if (entry.error) return '<article class="exchange">' + heading + noticeError(entry.error) + '</article>';
    if (!entry.result) return '<article class="exchange">' + heading + loading('waiting') + '</article>';
    const {result} = entry, route = result.route.decision;
    const claims = result.claims.filter((claim) => claim.ok);
    const template = claims.length && claims.every((claim) => claim.source === 'template');
    const content = result.refused ? '<p class="context-copy" lang="en">' + esc(result.answer) + '</p>' :
      claims.length ? claimList(claims,'chat',String(entry.id)) : '<p>' + e('noClaims') + '</p>';
    return '<article class="exchange">' + heading + '<span class="route" data-route="' + esc(route) + '">' + e(route) +
      '</span>' + (template ? '<p class="desc">' + e('template') + '</p>' : '') +
      content + (result.disclaimer ? '<p class="desc context-copy" lang="en">' + esc(result.disclaimer) + '</p>' : '') + '</article>';
  }).join('');
  const pending = messages.some((entry) => !entry.result && !entry.error);
  const form = recorded ? '' : '<form id="composer" class="composer"><input id="question" type="text" value="' + esc(state.draft) +
    '" maxlength="400" required aria-label="' + e('askInput') + '" placeholder="' + e('askInput') + '"><button class="button" type="submit"' +
    (pending ? ' disabled' : '') + '>' + e('ask') + '</button></form>';
  return head('assistant','assistantIntro') + '<div class="assistant-grid"><section class="card"><h2>' + e('history') + '</h2><div class="conversation" id="conversation" aria-live="polite">' +
    (entries || '<p class="empty">' + e('noChat') + '</p>') + '</div>' + form + '</section><aside class="card side-note"><h2>' +
    e('suggestions') + '</h2><div class="prompts">' + promptKeys.map((key) => '<button type="button" class="button secondary" data-prompt="' +
    key + '"' + (pending ? ' disabled' : '') + '>' + e(key) + '</button>').join('') + '</div><p>' + e(recorded ? 'recordedChat' : 'englishChat') +
    '</p><p>' + e('languageNote') + '</p></aside></div>';
}
async function ask(question,prompt) {
  const session = now(), history = session.history;
  if (!question || history.messages.some((m) => !m.result && !m.error)) return;
  const entry = {id:history.next++,prompt,question};
  history.messages.push(entry);
  state.draft = '';
  renderPage();
  try {
    entry.result = await api('/chat',{body:{pid:session.pid,date:session.date,question}});
  } catch (err) {
    entry.error = err;
  } finally {
    if (now()?.history === history && state.page === 'assistant') renderPage();
  }
}

const views = {overview,trends,insights,evidence:evidencePage,assistant};
function renderPage() {
  const el = $('view');
  el.innerHTML = now() ? views[state.page]() : '';
  el.classList.toggle('view',Boolean(now()));
  if (state.page === 'trends') renderPlots();
  if (state.page === 'evidence') renderEvidence();
  if ($('conversation')) $('conversation').scrollTop = $('conversation').scrollHeight;
}
function render() { chrome(); status(); renderPage(); }

$('participant').addEventListener('change',(event) => setPerson(event.target.value));
$('report-date').addEventListener('change',(event) => setDate(event.target.value));
$('language').addEventListener('change',(event) => {
  state.lang = event.target.value;
  try { localStorage.setItem('healthmate-language',state.lang); } catch {}
  render();
});
$('view').addEventListener('input',(event) => {
  const {id,value} = event.target;
  if (id === 'scrub') { state.cursor = Number(value); renderPlots(); }
  if (id === 'search') { state.search = value; state.selectedFact = ''; renderEvidence(); }
  if (id === 'question') state.draft = value;
});
$('view').addEventListener('change',(event) => {
  const {id,value} = event.target;
  if (id === 'category') { state.category = value; state.selectedFact = ''; renderEvidence(); }
  if (id === 'driver') {
    state.driver = value;
    renderPage();
    $('driver').focus();
  }
});
$('view').addEventListener('submit',(event) => {
  if (event.target.id !== 'composer') return;
  event.preventDefault();
  ask(state.draft.trim(),'');
});
$('view').addEventListener('pointermove',(event) => {
  const svg = event.target.closest('[data-plot]');
  if (!svg || event.pointerType === 'touch') return;
  const bounds = svg.getBoundingClientRect();
  const idx = Math.round((event.clientX-bounds.left-48)*(state.period-1)/(bounds.width-62));
  const cursor = Math.max(0,Math.min(state.period-1,idx));
  if (state.cursor !== cursor) { state.cursor = cursor; renderPlots(); }
});
document.addEventListener('click',(event) => {
  const link = event.target.closest('.nav-link,.brand,[data-open-daily]');
  if (link) {
    event.preventDefault();
    if (link.hasAttribute('data-open-daily')) state.kind = 'daily';
    navigate(link.hash.slice(1));
    return;
  }
  const button = event.target.closest('button');
  if (!button) return;
  const d = button.dataset;
  if ('retry' in d) { if (state.people.length) loadContext(); else start(); return; }
  if (d.range) { state.period = Number(d.range); state.cursor = state.period-1; renderPage(); }
  if (d.group) { state.group = d.group; renderPage(); }
  if (d.kind) { state.kind = d.kind; renderPage(); }
  if ('generate' in d) generateBrief();
  if (d.source) {
    state.source = d.source;
    state.chatScope = '';
    state.selectedFact = '';
    state.focusFact = false;
    renderPage();
    if (d.source === 'weekly') getWeekly();
  }
  if (d.citation) useCitation(button);
  if (d.prompt) ask(locale[d.prompt][0],d.prompt);
});
window.addEventListener('hashchange',() => navigate(location.hash.slice(1) || 'overview',false));
new ResizeObserver(renderPlots).observe($('main'));
if (pages.includes(location.hash.slice(1))) state.page = location.hash.slice(1);
document.querySelectorAll('[data-icon]').forEach((el) => el.innerHTML = icon(el.dataset.icon));
render();
start();
