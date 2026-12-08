const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('craftax_rl/viewer.html','utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(script); // syntax-check the complete production script
const code=script.slice(script.indexOf('$("play").onclick='),script.indexOf('document.addEventListener("keydown"'));
const nodes={play:{},follow:{checked:true},slider:{max:10},speed:{value:100}};
const context={$:id=>nodes[id],timer:null,idx:10,show:()=>{},setInterval:()=>1,clearInterval:()=>{},go:()=>{}};
vm.createContext(context);vm.runInContext(code,context);
nodes.play.onclick();assert.equal(context.idx,0);assert.equal(nodes.follow.checked,false);assert.equal(nodes.play.textContent,'Pause');
nodes.play.onclick();assert.equal(context.timer,null);assert.equal(nodes.play.textContent,'Play');
console.log('PASS: production viewer syntax and replay-at-end controls');
