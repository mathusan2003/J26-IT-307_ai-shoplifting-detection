"""Serve a local visual review UI for sequence-level person tracking labels."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import tempfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copy2
from threading import RLock
from urllib.parse import urlparse
import sys

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from src.ground_truth import (
    SEQUENCE_SCHEMA_VERSION,
    sequence_progress_summary,
    validate_sequence_image_paths,
    validate_tracking_sequence,
)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sequence tracking annotation</title>
<style>
:root{font-family:system-ui,Segoe UI,sans-serif;color:#17212b;background:#f2f5f7}
*{box-sizing:border-box}body{margin:0}header{background:#132d46;color:white;padding:12px 18px;position:sticky;top:0;z-index:2}
h1{font-size:19px;margin:0 0 4px}header p{margin:0;color:#d4e1ed;font-size:13px}
main{max-width:1450px;margin:auto;padding:16px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;margin-bottom:14px}
.card,.panel{background:white;border:1px solid #d5dde4;border-radius:8px;padding:12px}.card span{display:block;color:#596978;font-size:12px}.card b{font-size:20px}
.layout{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(290px,1fr);gap:12px}
.toolbar,.actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
button,select,input{font:inherit;border:1px solid #b9c5ce;border-radius:6px;padding:8px;background:white;color:#1c2b38}
button{cursor:pointer}button.primary{background:#1769aa;border-color:#1769aa;color:white}
.image-wrap{height:min(68vh,820px);min-height:320px;background:#111820;display:flex;align-items:center;justify-content:center;overflow:hidden}
canvas{max-width:100%;max-height:100%;touch-action:none;cursor:crosshair}.help{font-size:12px;color:#596978;line-height:1.45}
.field{margin:8px 0}.field label{display:block;font-size:12px;font-weight:650;margin-bottom:4px}input,select{width:100%}
#tracks{display:grid;gap:6px;margin:8px 0}.track-row{border:1px solid #e0e5e9;border-radius:6px;padding:8px;display:grid;grid-template-columns:auto minmax(72px,1fr) minmax(78px,1fr);gap:6px;align-items:center}
.track-row.selected{border-color:#e09b27;background:#fff9e9}.track-row select{font-size:12px;padding:5px}.track-row button{font-size:12px}
#message{min-height:24px;color:#1c6339;font-size:13px}#message.error{color:#a12020}
.warning{background:#fff5d8;border-left:4px solid #dc9a20;padding:9px;font-size:13px}
@media(max-width:850px){.layout{grid-template-columns:1fr}.image-wrap{height:55vh}}
</style></head>
<body>
<header><h1>Video-sequence tracking annotation</h1>
<p>IDs are stable only within this sequence. Do not reuse an ID across cameras without human evidence.</p></header>
<main>
<section class="cards" id="progress"></section>
<div class="warning">AI predictions are not loaded as labels. Review each frame visually. Saving edits invalidates that frame's previous review decision until you verify it again.</div>
<div class="layout" style="margin-top:12px">
 <section class="panel">
  <div class="toolbar"><button id="previous">← Previous</button><button id="next">Next →</button>
   <b id="frame-title">Loading sequence…</b><button id="save" class="primary">Save draft</button></div>
  <div class="image-wrap"><canvas id="canvas"></canvas></div>
  <div class="help">Click a box to select and drag to move; drag its lower-right handle to resize. Use Draw person box to add. Boxes use absolute-pixel x, y, width, height.</div>
  <div id="message" role="status" aria-live="polite"></div>
 </section>
 <section class="panel">
  <div class="field"><label for="reviewer">Reviewer label</label><input id="reviewer" placeholder="Name or initials"></div>
  <div class="field"><label for="person-id">Identity ID for new box</label><select id="person-id"></select></div>
  <div class="actions"><button id="new-id">Create new person ID</button><button id="draw-box">Draw person box</button><button id="delete-box">Remove selected box</button></div>
  <div id="tracks"></div>
  <div class="field"><label for="visibility">Selected person's visibility</label>
   <select id="visibility"><option>FULL</option><option>PARTIAL</option></select></div>
  <div class="field"><label for="occlusion">Selected person's occlusion</label>
   <select id="occlusion"><option>NONE</option><option>PARTIAL</option><option>HEAVY</option></select></div>
  <div class="field"><label>Frame decision</label>
   <div class="actions"><button data-status="VERIFIED">Verify frame</button><button data-status="CORRECTED">Mark corrected</button><button data-status="REJECTED">Reject frame</button></div>
   <span id="frame-status" class="help">UNREVIEWED</span></div>
  <p class="help">Verify empty frames after confirming no people are visible. A person's ID must be reused consistently across frames in this sequence. Each frame allows at most one box for an ID.</p>
 </section>
</div>
</main>
<script>
const state={doc:null,index:0,selected:-1,adding:false,drag:null,image:null,dirty:false};
const $=id=>document.getElementById(id), canvas=$("canvas"),ctx=canvas.getContext("2d");
function message(text,error=false){$("message").textContent=text;$("message").classList.toggle("error",error);}
function current(){return state.doc.frames[state.index];}
function stamp(){return new Date().toISOString();}
function invalidateReview(){
 const f=current();f.review_status="UNREVIEWED";f.reviewer="";f.reviewed_at=null;
 for(const track of f.tracks){track.review_status="UNREVIEWED";track.reviewer="";track.reviewed_at=null;}
 state.dirty=true;$("frame-status").textContent=f.review_status;
}
function personColor(id){const hue=(Number(id)*137.508)%360;return `hsl(${hue} 85% 55%)`;}
function render(){
 if(!state.doc)return;
 const f=current();$("frame-title").textContent=`${state.doc.camera_id}/${state.doc.sequence_id} · frame ${f.frame_number} · ${f.timestamp}`;
 $("frame-status").textContent=`${f.review_status}${f.reviewer?` · ${f.reviewer}`:""}`;
 canvas.width=f.image_width;canvas.height=f.image_height;
 const img=new Image();state.image=img;img.onload=()=>draw();img.onerror=()=>message("Could not load frame image.",true);img.src=`/frame/${state.index}?v=${Date.now()}`;
 $("previous").disabled=state.index===0;$("next").disabled=state.index>=state.doc.frames.length-1;
 renderIdentityOptions();renderTracks();
}
function draw(){
 if(!state.image||!state.image.complete)return;
 ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(state.image,0,0);
 current().tracks.forEach((t,i)=>{
  const [x,y,w,h]=t.bbox_xywh;ctx.lineWidth=i===state.selected?4:2;ctx.strokeStyle=personColor(t.person_id);ctx.strokeRect(x,y,w,h);
  ctx.fillStyle=personColor(t.person_id);ctx.font=`${Math.max(14,canvas.width/65)}px sans-serif`;
  ctx.fillText(`ID ${t.person_id}`,x+3,Math.max(18,y-5));
  if(i===state.selected)ctx.fillRect(x+w-8,y+h-8,16,16);
 });
}
function renderIdentityOptions(){
 const select=$("person-id"),previous=select.value;select.replaceChildren();
 for(const identity of state.doc.identities){const o=document.createElement("option");o.value=identity.person_id;o.textContent=`ID ${identity.person_id}`;select.append(o);}
 if(previous&&[...select.options].some(o=>o.value===previous))select.value=previous;
 else if(select.options.length)select.selectedIndex=0;
}
function renderTracks(){
 const root=$("tracks");root.replaceChildren();
 current().tracks.forEach((track,index)=>{
  const row=document.createElement("div");row.className="track-row"+(index===state.selected?" selected":"");
  const choose=document.createElement("button");choose.textContent=`ID ${track.person_id}`;choose.onclick=()=>{state.selected=index;$("visibility").value=track.visibility_status;$("occlusion").value=track.occlusion_status;renderTracks();draw();};
  row.append(choose);
  const visibility=document.createElement("select");for(const value of ["FULL","PARTIAL"]){const option=document.createElement("option");option.value=value;option.textContent=value;visibility.append(option);}visibility.value=track.visibility_status;
  visibility.onchange=()=>{track.visibility_status=visibility.value;invalidateReview();draw();};
  const occlusion=document.createElement("select");for(const value of ["NONE","PARTIAL","HEAVY"]){const option=document.createElement("option");option.value=value;option.textContent=value;occlusion.append(option);}occlusion.value=track.occlusion_status;
  occlusion.onchange=()=>{track.occlusion_status=occlusion.value;invalidateReview();draw();};
  row.append(visibility,occlusion);root.append(row);
 });
}
function point(event){const r=canvas.getBoundingClientRect();return{x:(event.clientX-r.left)*canvas.width/r.width,y:(event.clientY-r.top)*canvas.height/r.height};}
function clampBox(box){
 box[0]=Math.max(0,Math.min(canvas.width-1,box[0]));box[1]=Math.max(0,Math.min(canvas.height-1,box[1]));
 box[2]=Math.max(1,Math.min(canvas.width-box[0],box[2]));box[3]=Math.max(1,Math.min(canvas.height-box[1],box[3]));
 return box;
}
canvas.addEventListener("pointerdown",event=>{
 if(!state.doc)return;const p=point(event),tracks=current().tracks;
 if(state.adding){state.drag={mode:"add",start:p,end:p};canvas.setPointerCapture(event.pointerId);draw();return;}
 state.selected=-1;
 for(let i=tracks.length-1;i>=0;i--){
  const [x,y,w,h]=tracks[i].bbox_xywh;
  if(Math.abs(p.x-(x+w))<12&&Math.abs(p.y-(y+h))<12){state.selected=i;state.drag={mode:"resize",start:{x,y},offset:{x,y}};break;}
  if(p.x>=x&&p.x<=x+w&&p.y>=y&&p.y<=y+h){state.selected=i;state.drag={mode:"move",offset:{x:p.x-x,y:p.y-y}};break;}
 }
 renderTracks();canvas.setPointerCapture(event.pointerId);draw();
});
canvas.addEventListener("pointermove",event=>{
 if(!state.drag)return;const p=point(event),f=current();
 if(state.drag.mode==="add"){state.drag.end=p;draw();return;}
 const box=f.tracks[state.selected].bbox_xywh;
 if(state.drag.mode==="move"){box[0]=p.x-state.drag.offset.x;box[1]=p.y-state.drag.offset.y;}
 else{box[2]=p.x-state.drag.start.x;box[3]=p.y-state.drag.start.y;}
 clampBox(box);invalidateReview();draw();
});
canvas.addEventListener("pointerup",event=>{
 if(!state.drag)return;const drag=state.drag,p=point(event),f=current();
 if(drag.mode==="add"){
  const id=Number($("person-id").value),existing=f.tracks.some(t=>t.person_id===id);
  const x=Math.min(drag.start.x,p.x),y=Math.min(drag.start.y,p.y),w=Math.abs(p.x-drag.start.x),h=Math.abs(p.y-drag.start.y);
  if(!id)message("Create/select an identity ID before drawing a box.",true);
  else if(existing)message(`ID ${id} already has a box in this frame. Choose a different identity.`,true);
  else if(w>2&&h>2){
   f.tracks.push({person_id:id,bbox_xywh:clampBox([x,y,w,h]),visibility_status:$("visibility").value,occlusion_status:$("occlusion").value,review_status:"UNREVIEWED",reviewer:"",reviewed_at:null});
   state.selected=f.tracks.length-1;invalidateReview();renderTracks();
  }
  state.adding=false;$("draw-box").classList.remove("primary");
 }else if(drag.mode==="move"||drag.mode==="resize")invalidateReview();
 state.drag=null;draw();
});
function markFrame(status){
 const reviewer=$("reviewer").value.trim();if(!reviewer){message("Enter a reviewer label before recording a decision.",true);return;}
 const f=current(),at=stamp();f.review_status=status;f.reviewer=reviewer;f.reviewed_at=at;
 for(const track of f.tracks){track.review_status=status;track.reviewer=reviewer;track.reviewed_at=at;}
 state.dirty=true;$("frame-status").textContent=`${status} · ${reviewer}`;save();
}
async function save(){
 if(!state.doc)return;
 try{
  const response=await fetch("/api/sequence",{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify(state.doc)});
  const payload=await response.json();if(!response.ok)throw new Error((payload.errors||[payload.error||"Save failed."]).join("\n"));
  state.doc=payload.sequence;state.dirty=false;message("Saved. Previous JSON was backed up before updating.");render();updateProgress(payload.progress);
 }catch(error){message(error.message,true);}
}
function updateProgress(p){
 const items=[
  ["Sequences",p.total_sequences],["Frames",p.total_frames],["People boxes",p.people_annotated],
  ["Verified frames",p.verified_frames],["Unverified frames",p.unverified_frames],
  ["Corrected frames",p.corrected_frames],["Rejected frames",p.rejected_frames],
  ["Train sequences",p.training_sequences],["Validation sequences",p.validation_sequences],
  ["Held-out test sequences",p.held_out_test_sequences],["Verified test sequences ready",p.test_sequences_ready_for_evaluation]
 ];
 $("progress").replaceChildren(...items.map(([label,value])=>{const d=document.createElement("div");d.className="card";d.innerHTML=`<span>${label}</span><b>${value}</b>`;return d;}));
 const q=document.createElement("div");q.className="card";q.innerHTML=`<span>GT evaluation readiness</span><b>${p.evaluation_ready?"READY":"NOT READY"}</b>`;$("progress").append(q);
 if(p.quality_errors.length)message(`${p.quality_errors.length} sequence quality issue(s); check report/validation.`,true);
}
async function load(){
 try{
  const [a,b]=await Promise.all([fetch("/api/sequence"),fetch("/api/progress")]);
  if(!a.ok||!b.ok)throw new Error("Could not load sequence and annotation progress.");
  state.doc=await a.json();updateProgress(await b.json());render();
 }catch(error){message(error.message,true);}
}
$("previous").onclick=()=>{if(state.index>0){state.index--;state.selected=-1;render();}};
$("next").onclick=()=>{if(state.index<state.doc.frames.length-1){state.index++;state.selected=-1;render();}};
$("save").onclick=save;
$("new-id").onclick=()=>{
 const next=Math.max(0,...state.doc.identities.map(item=>Number(item.person_id)))+1;
 state.doc.identities.push({person_id:next});renderIdentityOptions();$("person-id").value=String(next);state.dirty=true;message(`Created sequence-local ID ${next}; visually confirm identity continuity.`);
};
$("draw-box").onclick=()=>{state.adding=!state.adding;$("draw-box").classList.toggle("primary",state.adding);message(state.adding?"Drag a box around one visible person.":"Drawing cancelled.");};
$("delete-box").onclick=()=>{
 if(state.selected<0)return message("Select a person box first.",true);
 current().tracks.splice(state.selected,1);state.selected=-1;invalidateReview();renderTracks();draw();
};
for(const button of document.querySelectorAll("[data-status]"))button.onclick=()=>markFrame(button.dataset.status);
$("visibility").onchange=()=>{if(state.selected>=0){current().tracks[state.selected].visibility_status=$("visibility").value;invalidateReview();draw();}};
$("occlusion").onchange=()=>{if(state.selected>=0){current().tracks[state.selected].occlusion_status=$("occlusion").value;invalidateReview();draw();}};
window.addEventListener("beforeunload",event=>{if(state.dirty){event.preventDefault();event.returnValue="";}});
load();
</script></body></html>"""


class SequenceStore:
    def __init__(self, sequence_path: Path, sequence_root: Path | None = None):
        self.path = sequence_path.resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Sequence JSON does not exist: {self.path}")
        self.root = (sequence_root or self.path.parent).resolve()
        if self.root not in self.path.parents:
            raise ValueError("sequence JSON must be inside --sequence-root")
        self.lock = RLock()
        self.sequence = self._read()
        self._validate(self.sequence)

    def _read(self) -> dict[str, object]:
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Sequence file must contain a JSON object")
        return value

    def _validate(self, value: object) -> list[str]:
        errors = validate_tracking_sequence(value)
        errors.extend(validate_sequence_image_paths(value, self.path.parent))
        if isinstance(value, dict) and value.get("schema_version") != SEQUENCE_SCHEMA_VERSION:
            errors.append(f"sequence schema_version must be {SEQUENCE_SCHEMA_VERSION}")
        return errors

    def get_sequence(self) -> dict[str, object]:
        with self.lock:
            return self._read()

    def get_image(self, index: int) -> Path:
        sequence = self.get_sequence()
        frames = sequence.get("frames")
        if not isinstance(frames, list) or index < 0 or index >= len(frames):
            raise IndexError("Unknown frame index")
        image = frames[index].get("image")
        path = (self.path.parent / str(image)).resolve()
        if self.path.parent.resolve() not in path.parents or not path.is_file():
            raise FileNotFoundError(f"Frame image does not exist inside the sequence directory: {image}")
        return path

    def save(self, payload: object) -> tuple[dict[str, object], dict[str, object]]:
        if not isinstance(payload, dict):
            raise ValueError("Request JSON must be an object")
        with self.lock:
            current = self._read()
            immutable_fields = (
                "schema_version",
                "camera_id",
                "sequence_id",
                "source_video_name",
                "frame_sampling_interval_ms",
                "split",
            )
            for field in immutable_fields:
                if payload.get(field) != current.get(field):
                    raise ValueError(f"{field} cannot be changed in the annotation UI")
            old_frames, new_frames = current.get("frames"), payload.get("frames")
            if not isinstance(old_frames, list) or not isinstance(new_frames, list) or len(old_frames) != len(new_frames):
                raise ValueError("Frame list and length cannot be changed in the annotation UI")
            static_fields = ("frame_number", "timestamp", "image", "image_width", "image_height")
            for index, (old, new) in enumerate(zip(old_frames, new_frames)):
                if not isinstance(old, dict) or not isinstance(new, dict):
                    raise ValueError(f"frames[{index}] must be an object")
                if any(old.get(field) != new.get(field) for field in static_fields):
                    raise ValueError(f"frames[{index}] source metadata cannot be changed")
            errors = self._validate(payload)
            if errors:
                raise ValueError("; ".join(errors))
            backup = self.path.with_name(
                f"{self.path.name}.backup-{datetime.now().astimezone().strftime('%Y%m%d-%H%M%S-%f')}"
            )
            copy2(self.path, backup)
            rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="", dir=self.path.parent,
                    prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
                ) as stream:
                    temporary = Path(stream.name)
                    stream.write(rendered)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(self.path)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            self.sequence = payload
        return payload, sequence_progress_summary(self.root)


class SequenceHandler(BaseHTTPRequestHandler):
    store: SequenceStore

    def log_message(self, format: str, *args: object) -> None:
        print(f"[sequence-review] {self.address_string()} {format % args}")

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/sequence":
            self._send_json(200, self.store.get_sequence())
        elif parsed.path == "/api/progress":
            self._send_json(200, sequence_progress_summary(self.store.root))
        elif parsed.path.startswith("/frame/"):
            try:
                index = int(parsed.path.removeprefix("/frame/"))
                image = self.store.get_image(index)
                body = image.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(image.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (ValueError, IndexError, FileNotFoundError) as exc:
                self._send_json(404, {"error": str(exc)})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_PUT(self) -> None:
        if urlparse(self.path).path != "/api/sequence":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("Request body must be between 1 byte and 2 MB")
            payload = json.loads(self.rfile.read(length))
            sequence, progress = self.store.save(payload)
            self._send_json(200, {"sequence": sequence, "progress": progress})
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})


def run_server(sequence_path: Path, port: int = 8767, sequence_root: Path | None = None) -> None:
    store = SequenceStore(sequence_path, sequence_root)

    class Handler(SequenceHandler):
        pass

    Handler.store = store
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Sequence JSON: {store.path}")
    print(f"Open http://127.0.0.1:{port}/ in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping sequence annotation server.")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True, type=Path, help="schema-v2 sequence JSON to review")
    parser.add_argument("--sequence-root", type=Path, help="directory scanned for sequence progress")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    run_server(args.sequence, args.port, args.sequence_root)


if __name__ == "__main__":
    main()
