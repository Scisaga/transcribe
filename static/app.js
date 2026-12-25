'use strict';

const mode = () => document.querySelector('[name="mode"]:checked').value;
const labels = {
  ar: '阿拉伯语',
  de: '德语',
  el: '希腊语',
  en: '英语',
  es: '西班牙语',
  fr: '法语',
  it: '意大利语',
  ja: '日语',
  ko: '韩语',
  nl: '荷兰语',
  pl: '波兰语',
  pt: '葡萄牙语',
  vi: '越南语',
  zh: '中文',
};
for (const key of ['zh', 'en', ...Object.keys(labels).filter((k) => !['en', 'zh'].includes(k))]) {
  $('language').add(new Option(labels[key], key));
}
let jobs = [],
  current = null,
  ready = false,
  busy = false,
  source = '',
  showing = null;
const media = $('audio');
// An illustrative waveform only in the empty state. Media previews use decoded peaks.
const heights = [
  3, 5, 9, 6, 12, 17, 8, 14, 6, 24, 31, 16, 20, 14, 33, 56, 38, 24, 32, 19, 9, 17, 29, 62, 46, 91, 52, 67, 38,
  42, 26, 14, 18, 10, 15, 29, 39, 68, 100, 78, 42, 69, 52, 26, 11, 37, 47, 32, 57, 40, 21, 14, 9, 12, 21, 29,
  45, 25, 32, 24, 18, 8, 11, 21, 16, 8, 12, 6, 5, 4,
];
for (const [i, h] of heights.entries()) {
  const line = document.createElement('i');
  line.style.height = h + '%';
  line.style.animationDelay = -i * 0.12 + 's';
  $('wave').append(line);
}
function toggle(id, show) {
  $(id).hidden = !show;
}
function notice(message = '') {
  $('notice').textContent = message;
  toggle('notice', !!message);
}
function update() {
  const align = mode() === 'align';
  $('explain').textContent = align
    ? '使用一份音频，保留文稿原字和数字。'
    : mode() === 'clean'
      ? '减少口头语与重复，可能改变措辞。'
      : '保留口头语和重复表达。';
  toggle('script', align);
  toggle('terms', !align);
  $('timing').options[2].disabled = align;
  if (align && $('timing').value === 'none') $('timing').value = 'sentence';
  const invalid = align && (jobs.length !== 1 || !$('transcript').value.trim());
  $('run').disabled = !ready || busy || !jobs.length || invalid;
  $('run').textContent = busy
    ? '处理中…'
    : align
      ? '开始对齐'
      : jobs.length > 1
        ? '开始转写 · ' + jobs.length + ' 个文件'
        : '开始转写';
  $('settings').disabled = $('files').disabled = busy;
  if (!busy)
    $('progress').textContent = !jobs.length
      ? '请选择文件'
      : invalid
        ? '对齐需要一个文件和一份文字稿'
        : !ready
          ? '等待模型就绪'
          : jobs.some((j) => j.result || j.error)
            ? '已完成 ' + jobs.filter((j) => j.result).length + ' / ' + jobs.length
            : '已选择 ' + jobs.length + ' 个文件';
}
async function health() {
  const h = await getHealth();
  ready = !!h?.backend_ready;
  if (h) $('device').textContent = [h.device_map, h.dtype, 'Batch ' + h.max_batch].join('  /  ');
  update();
  setTimeout(health, ready ? 20000 : 3000);
}
function queue() {
  $('queue').replaceChildren();
  for (const job of jobs) {
    const row = document.createElement('div');
    const btn = document.createElement('button');
    btn.textContent =
      (job.running ? '转写中' : job.error ? '失败' : job.result ? '已完成' : '待处理') + ' · ' + job.file.name;
    btn.title = job.file.name;
    btn.classList.toggle('selected', current === job);
    btn.onclick = () => selectJob(job);
    const remove = document.createElement('button');
    remove.textContent = '×';
    remove.disabled = busy;
    remove.setAttribute('aria-label', '移除 ' + job.file.name);
    remove.onclick = () => {
      jobs = jobs.filter((v) => v !== job);
      selectJob(current === job ? jobs[0] || null : current);
      update();
    };
    row.append(btn, remove);
    $('queue').append(row);
  }
}
function selectJob(job) {
  current = job;
  queue();
  if (showing !== job) {
    media.pause();
    media.removeAttribute('src');
    toggle('seek', false);
    peaks = null;
    if (source) URL.revokeObjectURL(source);
    if (job) {
      source = URL.createObjectURL(job.file);
      media.src = source;
    }
    showing = job;
    media.load();
  }
  toggle('player', !!job);
  $('title').textContent = job?.file.name || '';
  const data = job?.result;
  toggle('empty', !data);
  toggle('tabs', !!data);
  toggle('result', !!data);
  $('empty').querySelector('strong').textContent = job?.error
    ? '处理失败'
    : job?.running
      ? '正在处理…'
      : job
        ? '等待处理'
        : '等待音频';
  $('empty').querySelector('p').textContent = job?.error
    ? '请检查文件和处理方式后重试。'
    : job?.running
      ? '可在上方预听音频，请保持页面打开。'
      : job
        ? '确认处理方式后，点击开始按钮。'
        : '选择文件开始转写，完成后可按时间戳回听。';
  $('wave').classList.toggle('busy', Boolean(job?.running));
  const warning = job?.error || data?.alignment_warnings?.join(' · ') || '';
  toggle('warning', !!warning);
  $('warning').textContent = warning;
  $('meta').textContent = data
    ? [
        data.language,
        data.duration != null ? data.duration.toFixed(1) + ' 秒' : '',
        '用时 ' + job.seconds + ' 秒',
      ]
        .filter(Boolean)
        .join('  ·  ')
    : '';
  $('save').disabled = $('copy').disabled = !data;
  for (const opt of [...$('save').options].slice(3)) opt.disabled = !data?.sentences?.length || !!warning;
  if (data) view(data.sentences ? 'sentences' : 'text');
}
function stamp(value, separator = '.') {
  const ms = Math.round(value * 1000);
  return (
    [Math.floor(ms / 3600000), Math.floor(ms / 60000) % 60, Math.floor(ms / 1000) % 60]
      .map((v) => String(v).padStart(2, '0'))
      .join(':') +
    separator +
    String(ms % 1000).padStart(3, '0')
  );
}
function view(kind) {
  const data = current.result;
  for (const button of $('tabs').children) {
    button.hidden = button.dataset.tab !== 'text' && !data[button.dataset.tab];
    button.classList.toggle('selected', button.dataset.tab === kind);
  }
  const output = $('result');
  spans = kind === 'text' ? [] : data[kind];
  highlighted = null;
  output.replaceChildren();
  output.scrollTop = 0;
  if (kind === 'text') {
    output.textContent = data.text || '没有检测到语音。';
    return;
  }
  for (const span of data[kind]) {
    const row = document.createElement('div'),
      button = document.createElement('button'),
      body = document.createElement('span');
    row.className = 'cue';
    button.disabled = span.start == null;
    button.textContent = button.disabled ? '未对齐' : stamp(span.start);
    button.onclick = () => {
      media.currentTime = span.start;
      media.play().catch(() => notice('浏览器无法播放此格式，可下载文字稿。'));
    };
    body.textContent = span.text ?? span.word;
    row.append(button, body);
    output.append(row);
  }
  highlightCue();
}
function add(files) {
  if (busy || !files.length) return;
  notice();
  const added = Array.from(files, (file) => ({ file }));
  jobs.push(...added);
  selectJob(added[0]);
  update();
}
$('files').onchange = (e) => {
  add(e.target.files);
  e.target.value = '';
};
for (const event of ['dragover', 'dragleave', 'drop'])
  $('drop').addEventListener(event, (e) => {
    e.preventDefault();
    $('drop').classList.toggle('over', event === 'dragover');
    if (event === 'drop') add(e.dataTransfer.files);
  });
$('settings').oninput = update;
for (const btn of $('tabs').children) btn.onclick = () => view(btn.dataset.tab);
$('run').onclick = async () => {
  if (busy || $('run').disabled) return;
  busy = true;
  notice();
  update();
  const align = mode() === 'align';
  try {
    for (const [i, job] of jobs.entries()) {
      const form = new FormData(),
        timing = $('timing').value;
      form.set('file', job.file);
      form.set('language', $('language').value);
      form.set('response_format', 'verbose_json');
      if (align) form.set('transcript', $('transcript').value);
      else {
        form.set('transcript_mode', mode());
        if ($('prompt').value.trim()) form.set('prompt', $('prompt').value);
      }
      if (timing !== 'none') form.append('timestamp_granularities[]', 'sentence');
      if (timing === 'both') form.append('timestamp_granularities[]', 'word');
      $('progress').textContent = '处理第 ' + (i + 1) + ' 个，共 ' + jobs.length + ' 个文件';
      job.result = null;
      job.running = true;
      job.error = '';
      selectJob(job);
      const start = performance.now();
      try {
        const res = await fetch(align ? '/v1/audio/alignments' : '/v1/audio/transcriptions', {
          method: 'POST',
          body: form,
        });
        const payload = await res.json();
        if (!res.ok)
          throw new Error(
            payload.detail?.exception ||
              payload.detail?.message ||
              (typeof payload.detail === 'string' ? payload.detail : '请求失败，HTTP ' + res.status)
          );
        job.result = payload;
        job.seconds = ((performance.now() - start) / 1000).toFixed(1);
      } catch (e) {
        job.error = e.message;
      }
      job.running = false;
      selectJob(current);
    }
  } finally {
    busy = false;
    queue();
    update();
  }
};
$('copy').onclick = () => copyText($('copy'), current.result.text);
$('save').onchange = (e) => {
  const type = e.target.value,
    data = current.result;
  if (!type) return;
  let out = data.text;
  if (type === 'json') out = JSON.stringify(data, null, 2);
  if (type === 'srt' || type === 'vtt') {
    const srt = type === 'srt',
      sep = srt ? ',' : '.';
    out =
      (srt ? '' : 'WEBVTT\n\n') +
      data.sentences
        .map(
          (s, i) =>
            (srt ? i + 1 + '\n' : '') +
            stamp(s.start, sep) +
            ' --> ' +
            stamp(s.end, sep) +
            '\n' +
            s.text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;') +
            '\n\n'
        )
        .join('');
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([out], { type: 'text/plain;charset=utf-8' }));
  a.download = current.file.name.replace(/\.[^.]+$/, '') + '.' + type;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  e.target.value = '';
};

let peaks = null,
  spans = [],
  highlighted = null;
const seekTo = $('seekTo');
function highlightCue() {
  const t = media.currentTime;
  const index = spans.findIndex((s) => s.start != null && s.start <= t && t < s.end);
  const row = $('result').children[index];
  if (row !== highlighted) {
    highlighted?.classList.remove('playing');
    row?.classList.add('playing');
    highlighted = row;
  }
}
function drawPeaks() {
  if (!peaks) return;
  const canvas = $('peaks'),
    context = canvas.getContext('2d');
  const { width, height } = canvas;
  const progress = media.currentTime / media.duration;
  context.clearRect(0, 0, width, height);
  peaks.forEach((peak, i) => {
    context.fillStyle = i / peaks.length <= progress ? '#04715b' : '#9ccdc0';
    const h = Math.max(4, height * peak);
    context.fillRect((i * width) / peaks.length, (height - h) / 2, (width / peaks.length) * 0.65, h);
  });
  context.fillStyle = '#de7254';
  context.fillRect(width * progress, 0, 4, height);
  seekTo.value = progress;
  seekTo.setAttribute('aria-valuetext', stamp(media.currentTime));
}
media.ontimeupdate = () => {
  highlightCue();
  drawPeaks();
};
seekTo.oninput = () => {
  media.currentTime = Number(seekTo.value) * media.duration;
};
media.onloadedmetadata = async () => {
  const job = showing;
  // The standard player remains usable for long files and unsupported codecs.
  if (!job || !(media.duration > 0 && media.duration <= 600) || job.file.size > 24 * 1024 * 1024) return;
  try {
    const ctx = new OfflineAudioContext(1, 1, 16000);
    const audio = await ctx.decodeAudioData(await job.file.arrayBuffer());
    if (job !== showing) return;
    const data = audio.getChannelData(0);
    const bars = new Float32Array(220);
    for (let i = 0; i < data.length; i++) {
      const bar = Math.floor((i * bars.length) / data.length);
      bars[bar] = Math.max(bars[bar], Math.abs(data[i]));
    }
    const max = Math.max(0.01, ...bars);
    peaks = bars.map((v) => Math.sqrt(v / max) * 0.94);
    toggle('seek', true);
    drawPeaks();
  } catch {
    // Playback and server decoding do not depend on Web Audio support.
  }
};
health();
