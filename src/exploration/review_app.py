"""Minimal local human-in-the-loop review tool for corruption candidates (training images only).

Run from the repository root after notebook 03 has written a candidate manifest:

    uv run --locked --no-sync python src/review_app.py --reviewer <your-name>

then open http://127.0.0.1:8765 in a browser. Keyboard: 1 = clean, 2 = corrupted,
3 = uncertain, o/g/b/x = corruption type overlay/grey/blank/other, -> / n = next, <- / p = previous,
u = jump to next unreviewed, m = toggle estimated mask outline.

Design constraints (see AGENTS.md and the competition rules):
* Only development-fold training images can be served. Validation-fold and test images are refused,
  because hand labelling of validation/test records must not influence predictions.
* The original dataset is never modified. Decisions are appended to
  outputs/review/annotations_v1.csv (append-only log; the latest row per id wins), so a
  session can be resumed and every decision stays auditable.
* Dependencies: the Python standard library, NumPy, pandas and Pillow only.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spaghetti_utils as su  # noqa: E402

REVIEW_DIR = su.OUT / "review"
FIELDS = ["timestamp", "reviewer", "id", "label", "review_status", "corruption_type",
          "detector_score", "candidate_reason", "method_version", "note"]
STATUSES = {"clean", "corrupted", "uncertain"}
TYPES = {"none", "overlay", "grey", "blank", "other"}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Corruption review</title>
<style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:16px}
.row{display:flex;gap:16px;flex-wrap:wrap}img{width:512px;height:512px;image-rendering:pixelated;border:1px solid #444}
button{font-size:15px;margin:3px;padding:6px 10px}.sel{outline:3px solid #fc0}#meta{font-size:15px;line-height:1.6}
.k{color:#aaa;font-size:12px}</style></head><body>
<div id="bar"></div><div class="row"><img id="img"><div id="meta"></div></div>
<script>
let items=[],i=0,mask=true;
async function load(){items=await (await fetch('/api/items')).json();
 const first=items.findIndex(x=>!x.review_status);i=first<0?0:first;show();}
function show(){const it=items[i];if(!it)return;
 document.getElementById('img').src=`/img/${it.id}.png?mask=${mask?1:0}`;
 const done=items.filter(x=>x.review_status).length;
 document.getElementById('bar').innerHTML=`<b>${i+1}/${items.length}</b> reviewed ${done} &nbsp;|&nbsp;
 <span class=k>1 clean · 2 corrupted · 3 uncertain · o/g/b/x type · n/p next/prev · u next unreviewed · m mask</span>`;
 document.getElementById('meta').innerHTML=`<b>${it.id}</b><br>supplied label: <b>${it.label}</b> (${it.class_name})<br>
 candidate reason: ${it.candidate_reason}<br>detector score: ${(+it.detector_score).toFixed(3)}<br>
 grey image: ${it.grey}<br>pose: ${it.pose}<br><br>status: <b>${it.review_status||'—'}</b><br>type: <b>${it.corruption_type||'—'}</b><br>
 <input id=note placeholder="note" value="${it.note||''}" style="width:260px"><br>
 ${['clean','corrupted','uncertain'].map(s=>`<button class="${it.review_status==s?'sel':''}" onclick="mark('${s}')">${s}</button>`).join('')}<br>
 ${['none','overlay','grey','blank','other'].map(s=>`<button class="${it.corruption_type==s?'sel':''}" onclick="typ('${s}')">${s}</button>`).join('')}`;}
async function save(it){await fetch('/api/annotate',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({id:it.id,review_status:it.review_status,corruption_type:it.corruption_type||'',note:document.getElementById('note').value})});}
async function mark(s){const it=items[i];it.review_status=s;if(s=='clean')it.corruption_type='none';
 else if(!it.corruption_type||it.corruption_type=='none')it.corruption_type=it.suggested_type;await save(it);i=Math.min(i+1,items.length-1);show();}
async function typ(t){const it=items[i];it.corruption_type=t;if(it.review_status)await save(it);show();}
document.addEventListener('keydown',e=>{if(e.target.tagName=='INPUT')return;
 const m={'1':'clean','2':'corrupted','3':'uncertain'},t={o:'overlay',g:'grey',b:'blank',x:'other'};
 if(m[e.key])mark(m[e.key]);else if(t[e.key])typ(t[e.key]);
 else if(e.key=='n'||e.key=='ArrowRight'){i=Math.min(i+1,items.length-1);show();}
 else if(e.key=='p'||e.key=='ArrowLeft'){i=Math.max(i-1,0);show();}
 else if(e.key=='u'){const j=items.findIndex((x,k)=>k>i&&!x.review_status);if(j>=0){i=j;show();}}
 else if(e.key=='m'){mask=!mask;show();}});
load();
</script></body></html>"""


def latest_annotations(path: Path) -> pd.DataFrame:
    """Return the most recent decision per image id from the append-only log."""
    if not path.exists():
        return pd.DataFrame(columns=FIELDS)
    log = pd.read_csv(path, dtype={"id": "string"})
    return log.sort_values("timestamp").groupby("id", as_index=False).last()


class ReviewState:
    def __init__(self, manifest: Path, annotations: Path, reviewer: str):
        split = su.load_split()
        dev_ids = set(split.loc[split["role"] == "dev", "id"])
        cand = pd.read_csv(manifest, dtype={"id": "string"})
        refused = cand.loc[~cand["id"].isin(dev_ids), "id"]
        if len(refused):
            print(f"Refusing {len(refused)} non-development ids (validation/test are never reviewed).")
        self.cand = cand[cand["id"].isin(dev_ids)].reset_index(drop=True)
        self.dev_ids = set(self.cand["id"])
        self.annotations, self.reviewer = annotations, reviewer
        self.images = su.load_images("train")
        self.row_of = {i: k for k, i in enumerate(su.load_table("train")["id"])}
        # Prefer the agreement-based foreground/mask of notebook 02 §4 (covers the shaded neck too).
        estimate = su.CACHE / "overlay_foreground_estimate_v1.npz"
        if estimate.exists():
            z = np.load(estimate)
            self.template = (z["foreground"], z["mask"])
        else:
            try:
                self.template = su.load_overlay_template()
            except FileNotFoundError:
                self.template = None
        annotations.parent.mkdir(parents=True, exist_ok=True)

    def items(self):
        done = latest_annotations(self.annotations).set_index("id")
        out = []
        for r in self.cand.itertuples():
            d = done.loc[r.id] if r.id in done.index else None
            out.append({
                "id": r.id, "label": int(r.label), "class_name": su.CLASS_NAMES[int(r.label)],
                "detector_score": float(r.detector_score), "candidate_reason": r.candidate_reason,
                "grey": bool(r.grey), "suggested_type": r.suggested_type,
                "pose": f"scale {r.scale:.2f}, angle {int(r.angle)}, row {int(r.row)}, col {int(r.col)}",
                "review_status": "" if d is None else d["review_status"],
                "corruption_type": "" if d is None or pd.isna(d["corruption_type"]) else d["corruption_type"],
                "note": "" if d is None or pd.isna(d["note"]) else d["note"],
            })
        return out

    def png(self, image_id: str, show_mask: bool) -> bytes:
        rgb = np.asarray(self.images[self.row_of[image_id]])
        im = Image.fromarray(rgb).convert("RGB")
        r = self.cand.loc[self.cand["id"] == image_id].iloc[0]
        if show_mask and self.template is not None and r.detector_score > -1:
            mask, _ = su.render_overlay(r, template=self.template)
            edge = mask & ~np.pad(mask, 1)[2:, 1:-1] | mask & ~np.pad(mask, 1)[:-2, 1:-1] | \
                mask & ~np.pad(mask, 1)[1:-1, 2:] | mask & ~np.pad(mask, 1)[1:-1, :-2]
            arr = np.asarray(im).copy()
            arr[edge] = (255, 0, 255)
            im = Image.fromarray(arr)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()

    def annotate(self, payload: dict):
        image_id = payload["id"]
        if image_id not in self.dev_ids:
            raise ValueError("only development candidates can be annotated")
        if payload["review_status"] not in STATUSES or payload.get("corruption_type", "") not in TYPES | {""}:
            raise ValueError("invalid status/type")
        r = self.cand.loc[self.cand["id"] == image_id].iloc[0]
        new = not self.annotations.exists()
        with open(self.annotations, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({
                "timestamp": datetime.now(timezone.utc).isoformat(), "reviewer": self.reviewer,
                "id": image_id, "label": int(r.label), "review_status": payload["review_status"],
                "corruption_type": payload.get("corruption_type", ""), "detector_score": float(r.detector_score),
                "candidate_reason": r.candidate_reason, "method_version": r.method_version,
                "note": payload.get("note", "")[:500],
            })


def make_handler(state: ReviewState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if url.path == "/api/items":
                return self._send(200, json.dumps(state.items()).encode(), "application/json")
            if url.path.startswith("/img/") and url.path.endswith(".png"):
                image_id = url.path[5:-4]
                if image_id not in state.dev_ids:
                    return self._send(403, b"not a development candidate", "text/plain")
                show = parse_qs(url.query).get("mask", ["1"])[0] == "1"
                return self._send(200, state.png(image_id, show), "image/png")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/annotate":
                return self._send(404, b"not found", "text/plain")
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                state.annotate(payload)
            except (ValueError, KeyError, json.JSONDecodeError) as err:
                return self._send(400, str(err).encode(), "text/plain")
            return self._send(200, b"{}", "application/json")

        def log_message(self, *args):  # keep the terminal quiet
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REVIEW_DIR / "candidates_v1.csv")
    ap.add_argument("--annotations", type=Path, default=REVIEW_DIR / "annotations_v1.csv")
    ap.add_argument("--reviewer", required=True, help="your name or initials, stored with each decision")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    state = ReviewState(args.manifest, args.annotations, args.reviewer)
    print(f"{len(state.cand)} development candidates; annotations -> {args.annotations}")
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state)).serve_forever()


if __name__ == "__main__":
    main()
