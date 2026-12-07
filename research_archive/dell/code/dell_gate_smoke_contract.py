"""Explicit development-only smoke mode. Cannot authorize any real evaluation or submission."""
import json
from pathlib import Path
from dell_wave4_contract import clean,sha,require,MAN,SPL
def smoke_config(path,digest):
    require(path and digest and sha(path)==digest,'smoke config digest')
    c=json.loads(Path(path).read_text());require(c['status']=='SMOKE_ONLY' and c['authorized_scopes']==[] and c['manifest_sha256']==MAN and c['split_sha256']==SPL,'not isolated smoke configuration')
    return c
def smoke_rows():
    d=clean().query('fold != 0')
    tr=d[d.fold==1].head(4).reset_index(drop=True);va=d[d.fold==4].head(4).reset_index(drop=True)
    require(len(tr)==len(va)==4 and not set(tr.group)&set(va.group),'smoke groups')
    return tr,va
