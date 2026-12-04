
"""RAG Lab: animated view of how DocuMind answered a question."""
import json
import random

_HTML = r"""<!doctype html><html data-theme="__THEME__"><head><meta charset="utf-8">
<style>
:root{--bg:#0e1117;--fg:#e6e9ef;--mut:#9aa3b2;--card:#1a1f2b;--line:#2a3142;--acc:#20c997;--pos:#4dabf7;--neg:#ffa94d}
@media (prefers-color-scheme:light){html[data-theme=auto]{--bg:#fff;--fg:#1c2330;--mut:#5b6575;--card:#f3f5f9;--line:#d9dee8}}
html[data-theme=light]{--bg:#fff;--fg:#1c2330;--mut:#5b6575;--card:#f3f5f9;--line:#d9dee8}
*{box-sizing:border-box}body{margin:0;padding:12px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
button{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:6px 12px;cursor:pointer}
button.on,.card.sel{border-color:var(--acc)}.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
.note{color:var(--mut);margin:6px 0 10px}.demo{background:#7a4b00;color:#fff;border-radius:8px;padding:6px 10px;margin-bottom:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;cursor:default}.grid .card{cursor:pointer}
.txt{color:var(--mut);font-size:12.5px;margin-top:4px}.vb{display:grid;grid-template-columns:40px 1fr 52px;gap:6px;align-items:center;font:11px monospace;margin:3px 0}
.tr{position:relative;height:12px;background:var(--bg);border-radius:4px}.fl{position:absolute;top:0;bottom:0;transform:scaleX(0);animation:grow .7s forwards}
.fl.p{left:50%;background:var(--pos);transform-origin:left}.fl.n{right:50%;background:var(--neg);transform-origin:right}
.pop{opacity:0;animation:pop .5s forwards}.chip{display:inline-block;background:var(--bg);border:1px solid var(--acc);color:var(--acc);border-radius:10px;padding:0 7px;margin:1px;font-size:12px}
pre{white-space:pre-wrap;max-height:210px;overflow:auto;font-size:12px;margin:0}.row{margin:4px 0}.dim{opacity:.4}
@keyframes pop{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}@keyframes grow{to{transform:scaleX(1)}}@keyframes draw{to{stroke-dashoffset:0}}
.ln{stroke:var(--acc);stroke-width:2;stroke-dasharray:1;stroke-dashoffset:1;animation:draw 1s forwards}
@media(max-width:650px){.two{grid-template-columns:1fr}}
</style></head><body>
<div id="demo"></div><div class="bar" id="ctl"></div><h3 id="ttl" style="margin:6px 0 0"></h3><div class="note" id="desc"></div><div id="stage"></div>
<script>
const T=__TRACE__;
const P=T.params||{};

// Frontend display limit only. Backend retrieval remains untouched.
T.chunks=(T.chunks||[]).slice(0,5);
T.vector_hits=T.vector_hits||[];
T.keyword_hits=T.keyword_hits||[];
T.citations=T.citations||[];
T.kept=T.kept||T.kept_ids||[];

const E=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
const chunk=id=>T.chunks.find(c=>String(c.id)===String(id));
const short=(s,n)=>String(s||"").length>n?String(s).slice(0,n)+"…":String(s||"");
const query=T.query||{vec:[]};
const vectorPreview=8;

let cur=0,sel=(T.chunks[0]||{}).id,timer=null;

function bars(vec,d0){
 const values=(vec||[]).slice(0,vectorPreview);
 const b=E("div");
 if(!values.length){b.append(E("div","note","Embedding preview unavailable."));return b}
 const m=Math.max(...values.map(Math.abs),1e-9);
 values.forEach((v,i)=>{
  const r=E("div","vb pop");r.style.animationDelay=(d0+i*50)+"ms";
  const tr=E("div","tr"),f=E("div","fl "+(v>=0?"p":"n"));
  f.style.width=(Math.abs(v)/m*50)+"%";f.style.animationDelay=(d0+i*50)+"ms";
  tr.append(f);
  r.append(E("span","","dim "+i),tr,E("span","",Number(v).toFixed(3)));
  b.append(r);
 });
 return b;
}

function picker(st){
 const b=E("div","bar");
 T.chunks.forEach(c=>{
  const x=E("button",String(c.id)===String(sel)?"on":"","Chunk "+c.id);
  x.onclick=()=>{sel=c.id;show(cur)};
  b.append(x);
 });
 st.append(b);
}

const steps=[
{t:"1. Chunking",d:"The document is divided into overlapping pieces. Each chunk retains its source and page information.",f(st){
 st.append(E("div","note","Chunk size ≈ "+(P.chunk_size??"unknown")+" characters; overlap ≈ "+(P.overlap??"unknown")+". Showing the first 5 chunks only."));
 const g=E("div","grid");
 T.chunks.forEach((c,i)=>{
  const d=E("div","card pop"+(String(c.id)===String(sel)?" sel":""));
  d.style.animationDelay=i*110+"ms";
  d.append(E("b","","Chunk "+c.id+" · page "+(c.page??"unknown")),E("div","txt",short(c.text,220)));
  d.onclick=()=>{sel=c.id;show(cur)};
  g.append(d);
 });
 if(!T.chunks.length)g.append(E("div","note","No chunk details were returned."));
 st.append(g);
}},
{t:"2. Embeddings",d:"The embedding model converts text into numerical vectors that represent meaning.",f(st){
 picker(st);
 const c=chunk(sel)||T.chunks[0],w=E("div","two"),l=E("div","card"),r=E("div","card");
 if(!c){st.append(E("div","note","No chunk is available to visualize."));return}
 l.append(E("b","","Chunk "+c.id+" (text)"),E("div","txt",short(c.text,400)),E("div","note","↓ Embedding model ↓"));
 const vec=c.vec||[];
 r.append(E("b","","Embedding preview"),bars(vec,100),
  E("div","note","Showing "+Math.min(vec.length,vectorPreview)+" of "+(P.dim||"unknown")+" dimensions. The full vector is used internally; these values are only a preview."));
 w.append(l,r);st.append(w);
}},
{t:"3. Your question",d:"Your question is embedded using the same model so it can be compared with document chunks.",f(st){
 const first=T.vector_hits[0],c=first?chunk(first.id):null;
 const w=E("div","two"),l=E("div","card"),r=E("div","card");
 l.append(E("b","","Your question"),E("div","txt",T.question||""),bars(query.vec,100));
 if(c)r.append(E("b","","Closest displayed chunk: "+c.id),E("div","txt",short(c.text,180)),bars(c.vec,100));
 else r.append(E("b","","Closest search result"),E("div","note",first?"Chunk "+first.id+" is outside the five-chunk preview.":"No vector search result was returned."));
 w.append(l,r);st.append(w);
 st.append(E("div","note","Cosine distance compares the complete vectors. Lower distance means a closer match."));
}},
{t:"4. Search",d:"Vector search finds semantically similar chunks. Keyword search looks for matching words. A relevance filter decides what continues.",f(st){
 const w=E("div","two"),map=E("div","card"),lst=E("div","card");
 const pts=T.chunks.filter(c=>c.xy).map(c=>c.xy).concat(query.xy?[query.xy]:[]);
 if(pts.length){
  const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const X=v=>20+(v-x0)/((x1-x0)||1)*300,Y=v=>20+(v-y0)/((y1-y0)||1)*220,S="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(S,"svg");
  svg.setAttribute("viewBox","0 0 340 260");svg.setAttribute("width","100%");
  const mk=(n,a)=>{const e=document.createElementNS(S,n);for(const k in a)e.setAttribute(k,a[k]);return e};
  const kept=new Set(T.kept.map(String));
  T.vector_hits.forEach((h,i)=>{
   const c=chunk(h.id);
   if(c&&c.xy&&query.xy){
    const l=mk("line",{x1:X(query.xy[0]),y1:Y(query.xy[1]),x2:X(c.xy[0]),y2:Y(c.xy[1]),pathLength:1,class:"ln"});
    l.style.animationDelay=i*250+"ms";svg.append(l);
   }
  });
  T.chunks.forEach(c=>{
   if(!c.xy)return;
   const g=mk("circle",{cx:X(c.xy[0]),cy:Y(c.xy[1]),r:6,fill:kept.has(String(c.id))?"#20c997":"#6c7a93"});
   svg.append(g);
   const t=mk("text",{x:X(c.xy[0])+8,y:Y(c.xy[1])+4,fill:"#9aa3b2","font-size":11});
   t.textContent=c.id;svg.append(t);
  });
  if(query.xy){
   const t=mk("text",{x:X(query.xy[0])-8,y:Y(query.xy[1])+6,fill:"#ffd43b","font-size":22});
   t.textContent="★";svg.append(t);
  }
  map.append(E("b","","Chunk map (★ = your question)"),svg,E("div","note","2D projection of real embeddings; map distances are approximate. Green = passed the relevance filter."));
 }else{
  map.append(E("b","","Chunk map"),E("div","note","2D coordinates were not included in this trace."));
 }

 const kept=new Set(T.kept.map(String));
 lst.append(E("b","","Vector search results"));
 T.vector_hits.slice(0,5).forEach((h,i)=>{
  const isKept=kept.has(String(h.id));
  const r=E("div","row pop"+(isKept?"":" dim"));
  r.style.animationDelay=i*120+"ms";
  const distance=Number.isFinite(Number(h.distance))?" · distance "+Number(h.distance).toFixed(3):"";
  r.append(E("span","","#"+(i+1)+" · chunk "+h.id+distance+(isKept?" ✓ kept":" · not kept")));
  if(!chunk(h.id))r.append(E("div","txt","Outside the five-chunk preview."));
  lst.append(r);
 });
 if(!T.vector_hits.length)lst.append(E("div","note","No vector search results were returned."));

 if(P.hybrid&&T.keyword_hits.length){
  lst.append(E("div","note","Keyword search results"));
  T.keyword_hits.slice(0,5).forEach(h=>{
   const r=E("div","row pop");
   r.append(E("span","","Chunk "+h.id+" "));
   (h.terms||[]).forEach(t=>r.append(E("span","chip",t)));
   if(!(h.terms||[]).length)r.append(E("span","txt","Keyword terms not included in trace."));
   lst.append(r);
  });
 }
 w.append(map,lst);st.append(w);
}},
{t:"5. Answer",d:"The selected chunks and your question are sent to the language model. The answer must be grounded in the documents and cite its sources.",f(st){
 const w=E("div","two"),a=E("div","card"),b=E("div","card");
 a.append(E("b","","Prompt sent to the LLM"),E("pre","",T.prompt||"Prompt was not included in this trace."));
 b.append(E("b","","Generated answer"));
 const out=E("div","");b.append(out);w.append(a,b);st.append(w);
 let i=0;const txt=T.answer||"";
 const iv=setInterval(()=>{
  i+=3;out.textContent=txt.slice(0,i);
  if(i>=txt.length){
   clearInterval(iv);out.textContent="";
   txt.split(/(\[\d+\])/).forEach(p=>{
    const m=p.match(/^\[(\d+)\]$/);
    if(m){
     const ct=T.citations.find(c=>c.n==+m[1]),ch=ct&&chunk(ct.id),s=E("span","chip",p);
     if(ch)s.title="Chunk "+ch.id+", page "+ch.page+": "+short(ch.text,160);
     else s.title="Citation refers to a chunk outside the five-chunk preview.";
     out.append(s);
    }else out.append(document.createTextNode(p));
   });
  }
 },20);
}}];

function stop(){if(timer){clearInterval(timer);timer=null}render()}
function show(i){
 cur=Math.max(0,Math.min(steps.length-1,i));
 render();
 const st=document.getElementById("stage");
 st.replaceChildren();
 steps[cur].f(st);
}
function render(){
 const c=document.getElementById("ctl");c.replaceChildren();
 const mk=(t,fn,on)=>{
  const b=E("button",on?"on":"",t);b.onclick=fn;c.append(b);
 };
 mk("◀",()=>{stop();show(cur-1)});
 mk(timer?"⏸ Pause":"▶ Play",()=>{
  if(timer){stop();return}
  timer=setInterval(()=>{
   if(cur<steps.length-1)show(cur+1);
   else stop();
  },7000);
  render();
 },!!timer);
 mk("▶|",()=>{stop();show(cur+1)});
 steps.forEach((s,i)=>mk(String(i+1),()=>{stop();show(i)},i===cur));
 document.getElementById("ttl").textContent=steps[cur].t;
 document.getElementById("desc").textContent=steps[cur].d;
}
if(T.is_demo)document.getElementById("demo").append(E("div","demo","SAMPLE DATA: this walkthrough is not from your document. Ask a question to see real values."));
show(0);
</script></body></html>"""


def _safe_json(obj):
    """JSON that is safe inside a <script> tag."""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_html(trace, theme="auto"):
    return _HTML.replace("__THEME__", theme).replace("__TRACE__", _safe_json(trace))


def render_rag_lab(trace, height=680, theme="auto"):
    import streamlit.components.v1 as components
    components.html(build_html(trace, theme), height=height, scrolling=True)


def demo_trace():
    """Sample data for testing the visualizer only. Clearly labelled in the UI."""
    r = random.Random(7)
    texts = [
        "RAG finds relevant passages first, then asks an LLM to answer from them.",
        "A chunk is a small piece of a document that is searched on its own.",
        "An embedding is a list of numbers that captures the meaning of a text.",
        "Cosine distance measures how close two embeddings are. Lower is closer."
    ]
    xy = [[-0.8, 0.4], [-0.2, -0.6], [0.5, 0.5], [0.7, -0.3]]
    chunks = [
        {"id": i, "page": 1 + i // 2, "text": t, "xy": xy[i],
         "vec": [round(r.gauss(0, 0.08), 4) for _ in range(12)]}
        for i, t in enumerate(texts)
    ]
    return {
        "is_demo": True,
        "question": "What is an embedding?",
        "doc": {"name": "sample", "pages": 2},
        "params": {"chunk_size": 1000, "overlap": 200, "top_k": 3, "hybrid": True, "dim": 384},
        "chunks": chunks,
        "query": {"vec": [round(r.gauss(0, 0.08), 4) for _ in range(12)], "xy": [0.45, 0.3]},
        "vector_hits": [
            {"id": 2, "distance": 0.31},
            {"id": 3, "distance": 0.52},
            {"id": 1, "distance": 0.71}
        ],
        "keyword_hits": [{"id": 2, "terms": ["embedding"]}],
        "kept": [2, 3],
        "prompt": "Answer using ONLY the numbered passages.\n[1] " + texts[2] + "\n[2] " + texts[3] + "\nQuestion: What is an embedding?",
        "answer": "An embedding is a list of numbers that captures the meaning of a text [1].",
        "citations": [{"n": 1, "id": 2}]
    }
