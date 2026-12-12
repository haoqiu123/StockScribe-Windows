const $ = id => document.getElementById(id);
let directory = '', ready = false, busy = false, timer;
let syncTimer = null, syncFailures = 0;
function stopSync(message) {
  clearInterval(syncTimer); syncTimer = null; $('autosync').checked = false;
  $('sync-status').textContent = message || '自动同步已关闭。';
}
function syncResult(ok) {
  if (!$('autosync').checked) return;
  if (ok) {
    syncFailures = 0;
    $('sync-status').textContent = '最近同步：' + new Date().toLocaleTimeString() + '。每分钟更新本机会话副本；实际会员权限仍由 YouTube 确认。';
  } else {
    syncFailures++;
    $('sync-status').textContent = '本次同步失败，下一分钟重试。';
    if (syncFailures >= 3) stopSync('连续 3 次同步失败，已停止。请检查 Chrome 登录、本机服务和扩展，再重新开启。');
  }
}
async function request(path, options) {
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw Error(typeof value.detail === 'string' ? value.detail : '请求失败，请重试');
  return value;
}
async function refresh() {
  const state = await request('/api/youtube/session');
  $('disconnect').hidden = !state.enabled;
  if (state.connected) {
    $('status').textContent = '本机已保存 YouTube 登录会话。账号切换或会员视频读取失败时，请重新连接。';
    $('retry').hidden = false;
  }
}
request('/api/youtube/connector-info').then(value => {
  directory = value.directory; $('directory').textContent = directory;
}).catch(error => $('directory').textContent = error.message);
refresh().catch(error => $('status').textContent = error.message);
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText(directory); $('copy').textContent = '路径已复制'; }
  catch { $('status').textContent = '请手动选中上方文件夹路径并复制。'; }
};
function ping() { window.postMessage({source:'stockscribe-page',type:'ping'}, location.origin); }
const detection = setInterval(ping, 700);
setTimeout(() => { clearInterval(detection); if (!ready) $('extension').textContent = '尚未检测到扩展。请用 Chrome 加载扩展后刷新此页。'; }, 8000);
window.addEventListener('message', async event => {
  if (event.source !== window || event.origin !== location.origin || event.data?.source !== 'stockscribe-extension') return;
  const {type, result} = event.data;
  if (type === 'ping' && result?.ready) {
    ready = true; clearInterval(detection); $('extension').textContent = 'Chrome 连接扩展已就绪'; $('connect').disabled = busy;
  }
  if (type === 'connect' && busy) {
    clearTimeout(timer); busy = false; $('connect').disabled = !ready;
    if (result?.ok && result.connected) {
      try { await refresh(); $('status').textContent = '连接已保存。可以回到批量页面重置失败项，再点击开始 / 继续。'; syncResult(true); }
      catch(error) { $('status').textContent = error.message; syncResult(false); }
    } else { $('status').textContent = result?.error || '连接未成功，请重试。'; syncResult(false); }
  }
});
async function connect() {
  if (busy) return;
  if (!ready) { $('status').textContent = '尚未检测到扩展，请在 Chrome 中刷新此页。'; syncResult(false); return; }
  busy = true; $('connect').disabled = true; $('status').textContent = '正在连接当前 Chrome 的 YouTube 会话…';
  try {
    const pairing = await request('/api/youtube/pair', {method:'POST'});
    timer = setTimeout(() => {busy=false;$('connect').disabled=!ready;$('status').textContent='连接超时，请刷新本页再试。';syncResult(false);}, 20000);
    window.postMessage({source:'stockscribe-page',type:'connect',token:pairing.token}, location.origin);
  } catch(error) {busy=false;$('connect').disabled=!ready;$('status').textContent=error.message;syncResult(false);}
}
$('connect').onclick = connect;
$('autosync').onchange = () => {
  if (!$('autosync').checked) { stopSync(); return; }
  syncFailures = 0;
  clearInterval(syncTimer);
  $('sync-status').textContent = '自动同步已开启，请保持 Chrome 和本页打开。';
  syncTimer = setInterval(connect, 60000);
  connect();
};
window.addEventListener('pagehide', () => stopSync());
$('disconnect').onclick = async () => {
  if (busy) { $('status').textContent = '连接正在保存，请完成后再断开。'; stopSync(); return; }
  stopSync();
  try {await request('/api/youtube/session',{method:'DELETE'});$('disconnect').hidden=true;$('retry').hidden=true;$('status').textContent='已断开并删除本机保存的 YouTube 会话。';}
  catch(error) {$('status').textContent=error.message;}
};
