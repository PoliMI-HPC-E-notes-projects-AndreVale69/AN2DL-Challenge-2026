"""Validate format and optional probability agreement. Never submits to Kaggle."""
import argparse,json
import pandas as pd,numpy as np
from dell_wave4_contract import template,checked_probs,require,sha
def validate(path,probabilities=None):
    t=template();a=pd.read_csv(path)
    require(list(a.columns)==['id','label'],'columns must be id,label')
    require(len(a)==len(t) and a.id.is_unique and a.id.equals(t.id),'IDs must exactly match official sample submission in order')
    require(a.label.notna().all() and pd.api.types.is_integer_dtype(a.label) and a.label.between(0,9).all(),'labels must be integer 0..9')
    if probabilities:require(np.array_equal(a.label,checked_probs(probabilities,t.id).argmax(1)),'labels do not match argmax')
    return dict(valid=True,rows=len(a),sha256=sha(path),probabilities_sha256=sha(probabilities) if probabilities else None,uploaded=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--probabilities');a=p.parse_args();print(json.dumps(validate(a.csv,a.probabilities),indent=2))
if __name__=='__main__':main()
