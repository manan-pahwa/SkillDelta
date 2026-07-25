"""Minimal API + single-page UI for the normalization cascade.

Intentionally tiny (guide says keep the frontend minimal): one FastAPI app exposing the
cascade as JSON, plus a no-build HTML page to try it by hand. The same POST /normalize
endpoint is what the downstream matcher / resume parser will call.

Run:  ./.venv/Scripts/uvicorn.exe app.main:app --reload    (or: python app/main.py)
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from skilldelta_norm import config, db, review
from skilldelta_norm.cascade import SkillNormalizer

_state: dict[str, SkillNormalizer] = {}
# FastAPI runs sync endpoints in a threadpool; the shared SQLite connection (opened with
# check_same_thread=False) is not safe for concurrent use, so serialize DB access here.
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the in-memory index once at startup. The embedding model itself loads lazily
    # on the first query that reaches Tier 3.
    conn = db.connect(config.DB_PATH, check_same_thread=False)
    db.migrate(conn)  # bring an older DB up to date (adds resolution columns) in place
    _state["normalizer"] = SkillNormalizer(conn, enqueue=True)
    yield
    _state.clear()


app = FastAPI(title="Skill Delta — Normalization Cascade", version="0.1.0", lifespan=lifespan)


class NormalizeRequest(BaseModel):
    raw: Optional[str] = None
    raws: Optional[list[str]] = None


class ResolveRequest(BaseModel):
    cleaned: str                                   # the queue entry's cleaned key
    action: str                                    # 'alias' | 'new_skill' | 'reject'
    skill_id: Optional[int] = None                 # required for action='alias'
    canonical_name: Optional[str] = None           # required for action='new_skill'
    category: Optional[str] = "tech"
    embed: bool = False                            # new_skill: also compute a Tier-3 vector


@app.get("/healthz")
def healthz():
    idx = _state["normalizer"].index
    return {"status": "ok", "skills": len(idx.meta), "embeddings_loaded": idx.has_embeddings}


@app.post("/normalize")
def normalize(req: NormalizeRequest):
    norm = _state["normalizer"]
    with _lock:
        if req.raws is not None:
            results = norm.normalize_many(req.raws)
            return {"results": [r.model_dump() if r else None for r in results]}
        if req.raw is not None:
            r = norm.normalize(req.raw)
            return {"raw": req.raw, "result": r.model_dump() if r else None}
    return {"error": "provide 'raw' (string) or 'raws' (list of strings)"}


@app.get("/unresolved")
def unresolved(limit: int = 50, status: str = "pending"):
    conn = _state["normalizer"].conn
    with _lock:
        rows = db.list_unresolved(conn, status=status, limit=limit)
        counts = db.unresolved_status_counts(conn)
    return {"status": status, "counts": counts, "unresolved": [dict(r) for r in rows]}


@app.post("/unresolved/resolve")
def resolve(req: ResolveRequest):
    """Drain one entry from the review queue and hot-update the live index (guide §2 tier 4).

    The resolution is visible to /normalize immediately — no restart — because the
    resolvers mutate the same in-memory SkillIndex this app holds.
    """
    norm = _state["normalizer"]
    with _lock:
        try:
            if req.action == "alias":
                if req.skill_id is None:
                    return {"error": "action='alias' requires skill_id"}
                out = review.resolve_as_alias(norm.conn, req.cleaned, req.skill_id, index=norm.index)
            elif req.action == "new_skill":
                if not req.canonical_name:
                    return {"error": "action='new_skill' requires canonical_name"}
                embedder = None
                if req.embed:
                    from skilldelta_norm.embeddings import get_embedder

                    embedder = get_embedder()
                out = review.resolve_as_new_skill(
                    norm.conn, req.cleaned, req.canonical_name,
                    category=req.category, index=norm.index, embedder=embedder,
                )
            elif req.action == "reject":
                out = review.reject(norm.conn, req.cleaned)
            else:
                return {"error": f"unknown action {req.action!r}; use alias|new_skill|reject"}
        except review.ReviewError as exc:
            return {"error": str(exc)}
    return {"ok": True, **out}


@app.get("/skills/search")
def skills_search(q: str, limit: int = 15):
    """Find a target skill id by name/alias substring — feeds the review UI's 'alias' action."""
    conn = _state["normalizer"].conn
    like = f"%{q.strip()}%"
    with _lock:
        rows = conn.execute(
            "SELECT DISTINCT s.id, s.canonical_name, s.category FROM skills s "
            "LEFT JOIN skill_aliases a ON a.skill_id = s.id "
            "WHERE s.canonical_name LIKE ? OR a.alias LIKE ? ORDER BY s.id LIMIT ?",
            (like, like, limit),
        ).fetchall()
    return {"skills": [dict(r) for r in rows]}


@app.get("/", response_class=HTMLResponse)
def index():
    return _PAGE


@app.get("/review", response_class=HTMLResponse)
def review_page():
    return _REVIEW_PAGE


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Skill Delta — Normalization</title>
<style>
 body{font:15px/1.5 system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px;color:#111}
 h1{font-size:20px} .sub{color:#666;margin-top:-8px}
 input{width:100%;padding:10px;font-size:15px;box-sizing:border-box;border:1px solid #ccc;border-radius:6px}
 .hint{color:#888;font-size:13px;margin:6px 0 14px}
 .card{border:1px solid #e3e3e3;border-radius:8px;padding:12px 14px;margin:8px 0}
 .name{font-weight:600} .raw{color:#666}
 .tag{display:inline-block;font-size:12px;padding:1px 8px;border-radius:10px;color:#fff}
 .exact{background:#1a7f37} .fuzzy{background:#9a6700} .embedding{background:#0969da} .none{background:#cf222e}
 .meta{color:#666;font-size:13px;margin-top:4px}
</style></head><body>
 <h1>Skill Delta — Skill Normalization</h1>
 <p class="sub">Map a messy skill string onto a canonical ESCO entity. &middot; <a href="/review">review queue &rarr;</a></p>
 <input id="q" placeholder="e.g. react js, sklearn, k8s, C++, dockr" autofocus>
 <div class="hint">Enter = normalize. Comma-separate for a batch.</div>
 <div id="out"></div>
<script>
const q=document.getElementById('q'), out=document.getElementById('out');
q.addEventListener('keydown', e=>{ if(e.key==='Enter') go(); });
async function go(){
  const parts=q.value.split(',').map(s=>s.trim()).filter(Boolean);
  if(!parts.length) return;
  const r=await fetch('/normalize',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify(parts.length>1?{raws:parts}:{raw:parts[0]})});
  const d=await r.json();
  const items = d.results ? d.results.map((x,i)=>[parts[i],x]) : [[d.raw,d.result]];
  out.innerHTML = items.map(([raw,x])=>{
    if(!x) return `<div class="card"><span class="raw">${raw}</span> → `
      +`<span class="tag none">unresolved</span></div>`;
    return `<div class="card"><span class="name">${x.canonical_name}</span> `
      +`<span class="tag ${x.method}">${x.method}</span>`
      +`<div class="meta">raw: <span class="raw">${raw}</span> · confidence ${x.confidence.toFixed(3)}`
      +(x.matched_on?` · matched on “${x.matched_on}”`:``)
      +(x.category?` · ${x.category}`:``)+`</div></div>`;
  }).join('');
}
</script></body></html>"""


_REVIEW_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Skill Delta — Review Queue</title>
<style>
 body{font:15px/1.5 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#111}
 h1{font-size:20px} .sub{color:#666;margin-top:-8px}
 .counts{color:#444;font-size:13px;margin:8px 0 16px}
 .counts b{color:#111}
 .row{border:1px solid #e3e3e3;border-radius:8px;padding:10px 14px;margin:8px 0}
 .head{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
 .cleaned{font-weight:600} .miss{color:#888;font-size:12px}
 .actions{margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
 input{padding:6px 8px;font-size:13px;border:1px solid #ccc;border-radius:6px}
 button{padding:6px 10px;font-size:13px;border:1px solid #ccc;border-radius:6px;background:#f6f8fa;cursor:pointer}
 button.p{background:#1a7f37;color:#fff;border-color:#1a7f37}
 button.d{background:#cf222e;color:#fff;border-color:#cf222e}
 .sug{font-size:12px;color:#0969da;cursor:pointer;margin-right:8px}
 .msg{font-size:12px;margin-left:6px}
 .ok{color:#1a7f37} .err{color:#cf222e}
 a{color:#0969da}
</style></head><body>
 <h1>Skill Delta — Review Queue</h1>
 <p class="sub">Drain tier 4: promote an unresolved string to an alias / new skill, or reject it. <a href="/">&larr; normalize</a></p>
 <div class="counts" id="counts"></div>
 <div id="list"></div>
<script>
const list=document.getElementById('list'), countsEl=document.getElementById('counts');
async function load(){
  const d=await (await fetch('/unresolved?status=pending&limit=100')).json();
  const c=d.counts||{};
  countsEl.innerHTML=`pending <b>${c.pending||0}</b> &middot; resolved <b>${c.resolved||0}</b> &middot; rejected <b>${c.rejected||0}</b>`;
  if(!d.unresolved.length){ list.innerHTML='<p class="sub">Queue empty — nothing to review. 🎉</p>'; return; }
  list.innerHTML=d.unresolved.map(rowHtml).join('');
}
function rowHtml(r){
  const miss=r.best_method?`${r.best_method} ${(r.best_score??0).toFixed(2)}`:'no near-miss';
  const id=btoa(unescape(encodeURIComponent(r.cleaned))).replace(/=/g,'');
  return `<div class="row" id="r-${id}">
    <div class="head"><span class="cleaned">${r.raw}</span>
      <span class="miss">seen ${r.count}× &middot; nearest: ${miss}</span></div>
    <div class="actions">
      <input placeholder="canonical name" id="n-${id}" style="width:170px">
      <button class="p" onclick="act('${r.cleaned}','new_skill','n-${id}')">+ new skill</button>
      <input placeholder="skill id" id="s-${id}" style="width:80px">
      <button onclick="act('${r.cleaned}','alias','s-${id}')">attach alias</button>
      <button class="d" onclick="act('${r.cleaned}','reject')">reject</button>
      <span class="sug" onclick="suggest('${r.cleaned}','${id}')">find id…</span>
      <span class="msg" id="m-${id}"></span></div>
    <div id="sug-${id}" style="font-size:12px;margin-top:4px"></div></div>`;
}
async function suggest(cleaned,id){
  const box=document.getElementById('sug-'+id);
  const d=await (await fetch('/skills/search?q='+encodeURIComponent(cleaned))).json();
  box.innerHTML = d.skills.length
    ? d.skills.map(s=>`<span class="sug" onclick="document.getElementById('s-${id}').value=${s.id}">`
        +`${s.id}: ${s.canonical_name}</span>`).join(' · ')
    : '<span class="miss">no similar skill — create a new one</span>';
}
async function act(cleaned,action,inputId){
  const body={cleaned,action};
  if(action==='alias') body.skill_id=parseInt(document.getElementById(inputId).value,10);
  if(action==='new_skill') body.canonical_name=(document.getElementById(inputId).value||'').trim();
  const d=await (await fetch('/unresolved/resolve',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  if(d.ok){ load(); } else {
    const id=btoa(unescape(encodeURIComponent(cleaned))).replace(/=/g,'');
    const m=document.getElementById('m-'+id); if(m){ m.className='msg err'; m.textContent=d.error||'failed'; }
  }
}
load();
</script></body></html>"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
