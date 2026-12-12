if (location.origin === 'http://127.0.0.1:8000' && location.pathname === '/youtube-connect/') {
  window.addEventListener('message', async event => {
    if (event.source !== window || event.origin !== location.origin || event.data?.source !== 'stockscribe-page') return;
    const message = event.data;
    if (!['ping','connect'].includes(message.type)) return;
    try {
      const result = await chrome.runtime.sendMessage({type:message.type, token:message.token});
      window.postMessage({source:'stockscribe-extension',type:message.type,result}, location.origin);
    } catch {
      window.postMessage({source:'stockscribe-extension',type:message.type,result:{ok:false,error:'扩展已更新，请刷新页面重试'}}, location.origin);
    }
  });
}
