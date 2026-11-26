"""Bounded private Tailscale delivery of completed Wave 3 artifacts only.
No dataset images, outer predictions, prefix tensors, or older unchanged caches.
"""
import json,time,hashlib,tarfile,secrets,shutil,subprocess
from pathlib import Path
from http.server import HTTPServer,BaseHTTPRequestHandler
from hp_wave3 import W3,ROOT
from hp_foundation import sha
from hp_wave2 import atomic_json

def refresh(stage):
    import nbformat
    from nbclient import NotebookClient
    p=ROOT/"src/hp_03_foundation_model_wave3.ipynb"
    n=nbformat.read(p,as_version=4);NotebookClient(n,timeout=300,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute();nbformat.validate(n);tmp=p.with_suffix(".ipynb.tmp");nbformat.write(n,tmp);tmp.replace(p)
    log=ROOT/"src/RESEARCH_LOG_HP.md";raw=log.read_bytes()
    marker=b"<!-- HP-W3-MEASURED-RESULTS -->"
    orig=raw.split(marker,1)[0]
    parts=["<!-- HP-W3-MEASURED-RESULTS -->","",f"### Measured results snapshot ({stage})",""]
    for name in ("inference_summary.csv","inference_paired.json","train_folds.csv","capacity_selection.json"):
        f=W3/name
        if f.exists():parts.extend([name,"\x60\x60\x60",f.read_text(),"\x60\x60\x60",""])
    for f in sorted((W3/"train_oof").glob("*/metrics.json")):
        m=json.loads(f.read_text());parts.append(f"{f.parent.name}: "+json.dumps({k:m.get(k) for k in ("weighted_f1","macro_f1","nll","ece15","paired_vs_seed42","individual_f1","seed_sd_weighted_f1")}))
    temp=log.with_suffix(".md.tmp");temp.write_bytes(orig+"\n".join(parts).encode());temp.replace(log)
def pack(stage):
    out=W3/"delivery";out.mkdir(exist_ok=True)
    archive=out/f"hp_wave3_{stage}.tar"
    if archive.exists():return archive,sha(archive)
    files=[]
    if stage=="inference":
        for name in ("audit.json","inference_summary.csv","inference_paired.json"):files.append(W3/name)
        for name in ("inference","inference_oof"):files.extend(p for p in (W3/name).rglob("*") if p.is_file())
    else:
        for name in ("train_folds.csv","capacity_selection.json","pipeline_status.json"):files.append(W3/name)
        for name in ("train","train_oof","readiness"):
            files.extend(p for p in (W3/name).rglob("*") if p.is_file() and p.name!="last.pt")
        c=W3/"prefix_base_blocks2_224_c4"
        for name in ("metadata.json","qualification.json","ids.csv"):
            if (c/name).exists():files.append(c/name)
    files.extend(ROOT.glob("src/hp_wave3*.py"));files.extend([ROOT/"src/hp_03_foundation_model_wave3.ipynb",ROOT/"src/RESEARCH_LOG_HP.md"])
    entries={str(p.relative_to(W3)) if p.is_relative_to(W3) else str(p.relative_to(ROOT)):p for p in files}
    manifest={k:sha(p) for k,p in sorted(entries.items())}
    mf=out/f"{stage}_manifest.json";atomic_json(mf,manifest)
    tmp=archive.with_suffix(".tar.tmp")
    with tarfile.open(tmp,"w") as t:
        for k,p in sorted(entries.items()):t.add(p,arcname=k)
        t.add(mf,arcname="transfer_manifest.json")
    tmp.replace(archive);return archive,sha(archive)
def main():
    addr=subprocess.check_output(["tailscale","ip","-4"],text=True).strip();assert addr=="100.125.0.107"
    token=secrets.token_urlsafe(24);served=set();bundles={}
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            stage=self.path.rsplit("/",1)[-1]
            if self.client_address[0]!="100.81.226.65" or self.path!=f"/{token}/{stage}" or stage not in ("inference","final"):
                self.send_error(403);return
            if stage not in bundles:self.send_error(503,"Stage not ready");return
            p,h=bundles[stage];self.send_response(200);self.send_header("Content-Length",str(p.stat().st_size));self.send_header("X-Archive-SHA256",h);self.end_headers()
            with p.open("rb") as f:shutil.copyfileobj(f,self.wfile)
            served.add(stage);atomic_json(W3/"delivery"/"status.json",dict(served=sorted(served),bundles={k:{"sha256":v[1],"bytes":v[0].stat().st_size} for k,v in bundles.items()}));print("SERVED",stage,h,flush=True)
    s=HTTPServer((addr,0),H);s.timeout=5;print(f"PRIVATE_ENDPOINT http://{addr}:{s.server_port}/{token}",flush=True)
    end=time.monotonic()+12*3600
    while time.monotonic()<end and served!={"inference","final"}:
        if "inference" not in bundles and (W3/"inference_summary.csv").exists() and (W3/"inference_paired.json").exists():
            refresh("inference");bundles["inference"]=pack("inference");print("READY inference",bundles["inference"],flush=True)
        status=W3/"pipeline_status.json"
        st=json.loads(status.read_text()) if status.exists() else {}
        if st.get("stage")=="failed":
            print("Primary failed",st,flush=True)
            if "inference" in served:break
        if "final" not in bundles and st.get("stage")=="primary_complete" and (W3/"train_oof/three_seed_ensemble/metrics.json").exists():
            refresh("final");bundles["final"]=pack("final");print("READY final",bundles["final"],flush=True)
        s.handle_request()
    s.server_close();print("DELIVERY END",served,flush=True)
    assert served=={"inference","final"}
if __name__=="__main__":main()
