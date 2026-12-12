const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const elements=new Map(),intervals=new Map(),events={};
let next=0,pairCount=0,connectCount=0;
const element=id=>{if(!elements.has(id))elements.set(id,{checked:false,textContent:'',disabled:false,hidden:false});return elements.get(id);};
const window={addEventListener(name,fn){events[name]=fn;},postMessage(message){if(message.type==='connect')connectCount++;}};
const context={window,location:{origin:'http://127.0.0.1:8000'},document:{getElementById:element},navigator:{},Date,
 setInterval(fn,delay){const id=++next;intervals.set(id,{fn,delay});return id;},clearInterval(id){intervals.delete(id);},
 setTimeout(){return ++next;},clearTimeout(){},
 async fetch(url){if(url.endsWith('/pair'))pairCount++;return {ok:true,async json(){return url.endsWith('connector-info')?{directory:'test'}:url.endsWith('/pair')?{token:'x'.repeat(43)}:{connected:true,enabled:true};}};}
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../frontend/dist/youtube-connect/connect.js'),'utf8'),context);
const flush=()=>new Promise(resolve=>setImmediate(resolve));
const response=(type,result)=>events.message({source:window,origin:context.location.origin,data:{source:'stockscribe-extension',type,result}});
(async()=>{
 await flush();assert.equal(pairCount,0);assert.equal(connectCount,0);
 await response('ping',{ready:true});
 element('autosync').checked=true;element('autosync').onchange();await flush();
 assert.equal(pairCount,1);assert.equal(connectCount,1);
 const periodic=()=>[...intervals.values()].find(x=>x.delay===60000);
 assert.ok(periodic());
 await periodic().fn();assert.equal(pairCount,1,'overlapping requests must be suppressed');
 await response('connect',{ok:true,connected:true});
 await periodic().fn();await flush();assert.equal(pairCount,2);
 await response('connect',{ok:true,connected:true});
 element('autosync').checked=false;element('autosync').onchange();assert.equal(periodic(),undefined);
 element('autosync').checked=true;element('autosync').onchange();await flush();
 for(let i=0;i<3;i++){await response('connect',{ok:false,error:'test failure'});if(i<2){await periodic().fn();await flush();}}
 assert.equal(element('autosync').checked,false);assert.equal(periodic(),undefined);
 element('autosync').checked=true;element('autosync').onchange();await flush();await response('connect',{ok:true,connected:true});
 await element('disconnect').onclick();assert.equal(periodic(),undefined);assert.equal(element('autosync').checked,false);
 console.log('Session sync opt-in, periodic refresh, no overlap, stop/disconnect and failure backoff passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
