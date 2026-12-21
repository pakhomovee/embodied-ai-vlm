// Run with Node from runs/occlusion. Check the real offline bindings with a mock canvas.
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert')
const el={},noop=()=>{},canvas=new Proxy({},{get:()=>noop})
const mock=()=>({value:0,checked:true,innerHTML:'',add:noop,getContext:()=>canvas})
const env={Option:function(){},Image:class {decode(){assert.ok(fs.existsSync(this.src),this.src);return Promise.resolve()}},clearInterval:noop}
env.document={getElementById:id=>el[id]??=mock(),createElement:mock,body:{appendChild(s){vm.runInContext(fs.readFileSync(s.src,'utf8'),env)}}}
vm.createContext(env)
vm.runInContext(fs.readFileSync('catalog.js','utf8'),env)
vm.runInContext(fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0],env)
vm.runInContext(`(async()=>{
let count=0;
for(const k in catalog){
 $('ep').value=k;load()
 for (const role of catalog[k]){
  $('obj').value=role;select()
  for (const v in track.views){
    if(track.views[v].length!==series.frames.length)throw Error(k)
    if(v==='front')continue
    $('view').value=v;idx=0;await draw();idx=series.frames.length-1;await draw()
  }
  count++
 }
}
return count
})()`,env).then(n=>{assert.equal(n,450);console.log(n,'tracks OK')})
