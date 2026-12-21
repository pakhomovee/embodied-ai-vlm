// Smoke-test local viewer navigation and file bindings without GPU rendering.
// Run from runs/phase4b using node ../../scripts/phase4b/check_viewer.js.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert')
const store={},noop=()=>{},canvas=new Proxy({},{get:()=>noop})
function mock(){return {value:0,innerHTML:'',add:noop,append:noop,removeAttribute:noop,getContext:()=>canvas}}
const ctx={Option:function(){},Image:class {decode(){assert.ok(fs.existsSync(this.src),this.src);return Promise.resolve()}}}
ctx.window=ctx
ctx.document={getElementById:id=>store[id]??=mock(),createElement:mock,body:{appendChild(s){vm.runInContext(fs.readFileSync(s.src,'utf8'),ctx)}}}
vm.createContext(ctx)
vm.runInContext(fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0],ctx)
vm.runInContext(`
for (const [k,v] of Object.entries(data.episodes)){
  $('episode').value=k;init()
  if(ref.length!==trial.length || !a || !b || a.signals.length!==b.signals.length)throw Error(k)
  if(!v.samples)continue
  for(const z of v.samples){
    $('side').value=ref.findIndex(r=>r.role===z.role&&r.side===z.s)
    $('camera').value=z.view==='front'?'Top':'Wrist'
    select()
    seek(z.i)
    if(!last.startsWith(z.file))throw Error(z.file)
  }
}
`,ctx)
console.log('All 250 episode selectors and sampled frame links passed')
