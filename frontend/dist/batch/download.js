'use strict';

const activeDownloads = new WeakSet();

async function saveBatchDownload(url, link, showStatus) {
  if (activeDownloads.has(link)) return;
  activeDownloads.add(link);
  const label = link.textContent;
  link.textContent = '正在打包字幕…';
  link.setAttribute('aria-disabled', 'true');
  showStatus('正在打包已完成的字幕，请稍候…');
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120000);
  try {
    const response = await fetch(url, {cache: 'no-store', signal: controller.signal});
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === 'string' ? error.detail : '字幕打包失败，请稍后重试。');
    }
    if (!response.headers.get('Content-Type')?.includes('application/zip')) {
      throw new Error('服务器未返回字幕压缩包，请刷新页面后重试。');
    }
    const blob = await response.blob();
    if (!blob.size) throw new Error('字幕压缩包为空，请重试。');
    const objectUrl = URL.createObjectURL(blob);
    const save = document.createElement('a');
    save.href = objectUrl;
    save.download = 'StockScribe字幕合集.zip';
    save.hidden = true;
    document.body.append(save);
    try {
      save.click();
    } finally {
      save.remove();
      setTimeout(() => URL.revokeObjectURL(objectUrl), 60000);
    }
    showStatus('字幕合集已准备好，浏览器已开始下载。');
  } catch (error) {
    showStatus(error.name === 'AbortError' ? '打包超时，请稍后重试。' : `下载失败：${error.message}`);
  } finally {
    clearTimeout(timeout);
    activeDownloads.delete(link);
    link.textContent = label;
    link.removeAttribute('aria-disabled');
  }
}
