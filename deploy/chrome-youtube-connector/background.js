const BASE = 'http://127.0.0.1:8000';

function allowedSender(sender) {
  try {
    const url = new URL(sender.url);
    return sender.id === chrome.runtime.id && url.origin === BASE && url.pathname === '/youtube-connect/';
  } catch { return false; }
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (!allowedSender(sender)) return false;
  if (message.type === 'ping') { reply({ready:true}); return false; }
  if (message.type !== 'connect' || !/^[A-Za-z0-9_-]{43}$/.test(message.token || '')) return false;
  (async () => {
    try {
      const cookies = (await chrome.cookies.getAll({domain:'youtube.com'})).filter(cookie => {
        const domain = cookie.domain.replace(/^\./, '').toLowerCase();
        return domain === 'youtube.com' || domain.endsWith('.youtube.com');
      }).map(({name,value,domain,path,secure,hostOnly,expirationDate}) =>
        ({name,value,domain,path,secure,hostOnly,expirationDate}));
      const response = await fetch(BASE + '/api/youtube/chrome-session', {
        method:'POST', credentials:'omit', redirect:'error',
        headers:{'Content-Type':'text/plain'},
        body:JSON.stringify({token:message.token, cookies}),
      });
      const result = await response.json();
      // Never pass cookies back through the content script, page, or console.
      reply(response.ok ? {ok:true,connected:result.connected} :
        {ok:false,error:typeof result.detail === 'string' ? result.detail : '连接失败，请重试'});
    } catch {
      reply({ok:false,error:'连接失败，请确认本机 StockScribe 正在运行，再刷新此页面重试'});
    }
  })();
  return true;
});
