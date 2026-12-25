'use strict';
const $ = (id) => document.getElementById(id);
for (const link of document.querySelectorAll('nav a, footer a')) {
  if (link.pathname === location.pathname) link.setAttribute('aria-current', 'page');
  else if (location.pathname === '/') {
    // Keep the current files and results when consulting the guides.
    link.target = '_blank';
    link.rel = 'noopener';
  }
}
async function copyText(button, text) {
  const label = button.querySelector('span');
  const initial = (label.dataset.title ??= label.textContent);
  try {
    try {
      if (!navigator.clipboard) throw new Error();
      await navigator.clipboard.writeText(text);
    } catch {
      const tmp = document.createElement('textarea');
      tmp.value = text;
      tmp.style.cssText = 'position:fixed;left:-9999px;top:0';
      document.body.append(tmp);
      tmp.select();
      const ok = document.execCommand('copy');
      tmp.remove();
      button.focus({ preventScroll: true });
      if (!ok) throw new Error();
    }
    label.textContent = '已复制';
  } catch {
    label.textContent = '请手动复制';
  }
  setTimeout(() => (label.textContent = initial), 1500);
}
async function getHealth() {
  const badge = $('health');
  let health;
  try {
    const response = await fetch('/health', { cache: 'no-store', signal: AbortSignal.timeout(8000) });
    if (!response.ok) throw new Error();
    health = await response.json();
    badge.querySelector("span").textContent = health.backend_ready
      ? '服务就绪'
      : health.model_loading
        ? '加载中'
        : '未就绪';
    badge.title = health.backend_last_error || health.model_id;
  } catch {
    badge.querySelector("span").textContent = '离线';
  }
  badge.classList.toggle('ready', !!health?.backend_ready);
  return health;
}
