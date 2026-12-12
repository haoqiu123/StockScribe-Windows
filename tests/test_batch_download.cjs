const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

function fixture(fetch) {
  const attributes = new Map(), timers = new Map(), messages = [];
  let clicks = 0, revoked = 0, timerId = 0;
  const link = {
    textContent: '下载已完成字幕 ZIP',
    setAttribute: (key, value) => attributes.set(key, value),
    removeAttribute: key => attributes.delete(key),
  };
  const context = {
    fetch, AbortController,
    URL: {createObjectURL: () => 'blob:subtitle-zip', revokeObjectURL: () => revoked++},
    document: {
      body: {append() {}},
      createElement: () => ({click() {clicks++;}, remove() {}}),
    },
    setTimeout(fn, delay) {const id = ++timerId; timers.set(id, {fn, delay}); return id;},
    clearTimeout(id) {timers.delete(id);},
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../frontend/dist/batch/download.js'), 'utf8'), context);
  return {link, attributes, timers, messages, run: () => context.saveBatchDownload('/download', link, text => messages.push(text)),
    get clicks() {return clicks;}, get revoked() {return revoked;}};
}

const zipResponse = {ok: true, headers: {get: () => 'application/zip'}, blob: async () => ({size: 1234})};

(async () => {
  let resolve, requests = 0;
  const success = fixture(() => {requests++; return new Promise(done => {resolve = done;});});
  const first = success.run();
  await success.run();
  assert.equal(requests, 1, 'duplicate clicks must not start another archive');
  assert.equal(success.attributes.get('aria-disabled'), 'true');
  resolve(zipResponse);
  await first;
  assert.equal(success.clicks, 1);
  assert.equal(success.attributes.has('aria-disabled'), false);
  assert.equal(success.link.textContent, '下载已完成字幕 ZIP');
  assert.match(success.messages.at(-1), /已开始下载/);
  [...success.timers.values()].find(t => t.delay === 60000).fn();
  assert.equal(success.revoked, 1);
  assert.equal([...success.timers.values()].some(t => t.delay === 120000), false);

  const failure = fixture(async () => ({ok: false, json: async () => ({detail: '字幕合集正在打包，请稍候再试'})}));
  await failure.run();
  assert.equal(failure.clicks, 0);
  assert.match(failure.messages.at(-1), /正在打包/);
  assert.equal(failure.attributes.has('aria-disabled'), false);

  const invalid = fixture(async () => ({ok: true, headers: {get: () => 'text/html'}}));
  await invalid.run();
  assert.equal(invalid.clicks, 0);
  assert.match(invalid.messages.at(-1), /未返回字幕压缩包/);

  const empty = fixture(async () => ({...zipResponse, blob: async () => ({size: 0})}));
  await empty.run();
  assert.equal(empty.clicks, 0);
  assert.match(empty.messages.at(-1), /压缩包为空/);

  const timeout = fixture((url, {signal}) => new Promise((resolve, reject) => {
    signal.addEventListener('abort', () => reject(Object.assign(new Error('timeout'), {name: 'AbortError'})));
  }));
  const pending = timeout.run();
  [...timeout.timers.values()].find(t => t.delay === 120000).fn();
  await pending;
  assert.match(timeout.messages.at(-1), /打包超时/);
  assert.equal(timeout.clicks, 0);
  assert.equal(timeout.attributes.has('aria-disabled'), false);
  console.log('Batch downloads: success, duplicate click suppression, API error, invalid/empty response and timeout passed.');
})().catch(error => {console.error(error); process.exitCode = 1;});
