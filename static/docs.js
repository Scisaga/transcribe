'use strict';

for (const span of document.querySelectorAll('[data-origin]')) span.textContent = location.origin + (span.dataset.path || '');
for (const block of document.querySelectorAll('.endpoint,figure')) {
  const button = document.createElement('button');
  button.className = 'copy-code';
  button.innerHTML = '<svg><use href="#ic-copy"/></svg><span>复制</span>';
  const content = block.querySelector('code');
  button.onclick = () => copyText(button, content.textContent);
  (block.querySelector('figcaption') || block).append(button);
}
for (const button of document.querySelectorAll('[data-sample]')) {
  button.onclick = () => {
    for (const other of button.parentNode.children) {
      $(other.dataset.sample).hidden = other !== button;
      other.setAttribute('aria-pressed', String(other === button));
    }
  };
}
const sections = [...document.querySelectorAll('article section')];
const links = [...document.querySelectorAll('aside a[href^="#"]')];
function markSection() {
  let current = sections[0];
  for (const section of sections) if (section.getBoundingClientRect().top < 140) current = section;
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2)
    current = sections.at(-1);
  for (const link of links) {
    if (link.hash === '#' + current.id) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll', markSection, { passive: true });
markSection();
getHealth().then((h) => {
  if (h && $('limit')) $('limit').textContent = h.mcp_max_input_bytes / 1048576 + ' MiB';
});
async function probe() {
  const headers = { 'Content-Type': 'application/json', Accept: 'application/json, text/event-stream' };
  const signal = AbortSignal.timeout(10000);
  async function call(method, id, params = {}) {
    const response = await fetch('/mcp/', {
      method: 'POST',
      headers,
      signal,
      body: JSON.stringify({ jsonrpc: '2.0', method, params, id }),
    });
    if (response.status === 421 || response.status === 403)
      throw new Error('访问被拒绝，请核对来源网段和服务地址。Docker 部署请使用服务器的 10.x 地址。');
    if (!response.ok) throw new Error('连接失败，HTTP ' + response.status);
    if (id === undefined) return;
    const value = await response.json();
    if (!value.result) throw new Error(value.error?.message || '未收到 MCP 结果。');
    return value.result;
  }
  const info = await call('initialize', 1, {
    protocolVersion: '2025-06-18',
    capabilities: {},
    clientInfo: { name: 'transcribe-guide', version: '2.0.0' },
  });
  headers['MCP-Protocol-Version'] = info.protocolVersion;
  await call('notifications/initialized');
  const { tools } = await call('tools/list', 2);
  if (!tools.some((t) => t.name === 'transcribe_audio')) throw new Error('已连接，未发现转写工具。');
  return '连接成功，已发现 transcribe_audio 工具。';
}
if ($('check'))
  $('check').onclick = async () => {
    $('check').disabled = true;
    const status = $('probe-status');
    status.textContent = '正在连接…';
    status.className = '';
    try {
      status.textContent = await probe();
      status.className = 'success';
    } catch (error) {
      status.textContent = error.name === 'TimeoutError' ? '连接超时，请重试。' : error.message;
      status.className = 'failure';
    } finally {
      $('check').disabled = false;
    }
  };
