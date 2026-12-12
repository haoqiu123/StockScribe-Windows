const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
let listener, reads = 0, calls = [];
const source = fs.readFileSync(path.join(__dirname,'../deploy/chrome-youtube-connector/background.js'),'utf8');
const context = {
  URL,
  chrome: {
    runtime: {id:'a'.repeat(32),onMessage:{addListener(fn){listener=fn;}}},
    cookies: {async getAll(options){
      reads++; assert.equal(options.domain,'youtube.com');
      return [{domain:'.youtube.com',name:'SAPISID',value:'TEST-ONLY',path:'/',secure:true},
              {domain:'.example.com',name:'unrelated',value:'DO-NOT-SEND',path:'/'}];
    }},
  },
  async fetch(url,options){
    calls.push({url,options});
    assert.equal(url,'http://127.0.0.1:8000/api/youtube/chrome-session');
    assert.equal(options.credentials,'omit');
    assert.equal(options.redirect,'error');
    const body=JSON.parse(options.body);
    assert.equal(body.cookies.length,1);
    assert.equal(body.cookies[0].domain,'.youtube.com');
    assert.ok(!options.body.includes('DO-NOT-SEND'));
    return {ok:true,async json(){return {connected:true};}};
  },
};
vm.runInNewContext(source,context);
(async()=>{
  const request={type:'connect',token:'x'.repeat(43)};
  for(const sender of [
    {id:'a'.repeat(32),url:'https://youtube.com/'},
    {id:'a'.repeat(32),url:'http://127.0.0.1:8001/youtube-connect/'},
    {id:'b'.repeat(32),url:'http://127.0.0.1:8000/youtube-connect/'},
  ]) assert.equal(listener(request,sender,()=>{}),false);
  assert.equal(reads,0);
  const sender={id:'a'.repeat(32),url:'http://127.0.0.1:8000/youtube-connect/'};
  const result=await new Promise(resolve=>{assert.equal(listener(request,sender,resolve),true);});
  assert.equal(result.ok,true);assert.equal(reads,1);assert.equal(calls.length,1);
  assert.ok(!JSON.stringify(result).includes('TEST-ONLY'));
  console.log('Chrome connector isolation, cookie scope and response redaction passed.');
})().catch(error=>{console.error(error.message);process.exitCode=1;});
