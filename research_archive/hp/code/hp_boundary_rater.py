"""Blinded external-rater study on the class 0/7 and 6/7 boundaries (training images only).

Diagnostic only: rater answers never become labels, targets or training signal.
Codex sees only a temp dir with the official class-example sheet and coded PNGs
(no ids, labels or predictions). Usage: python src/hp_boundary_rater.py run|score
"""
import json, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd

O = Path(__file__).resolve().parents[1] / "outputs/runs/hp/wave11_boundary_rater_20261129"
B, RAW, BATCH = O / "blind", O / "raw", 10
PROMPT = """You are an independent visual rater. The first image is the official reference sheet with one clean example per class.
Classify each remaining galaxy image into exactly one class 0-9:
0 Spaghetti alla rinfusa: a tangled mess; disturbed, nobody knows what happened here.
1 Gemelli: two of them, getting a bit too close (merging/interacting pair).
2 Gnocchi: round, smooth, reassuringly boring.
3 Ravioli: round-ish, smooth-ish, somewhere in between.
4 Penne: smooth and cigar-shaped.
5 Fusilli con la sbarra: a spiral with a bar across the middle.
6 Fusilli stretti: a tightly wound spiral.
7 Riccioli: a loose, relaxed spiral.
8 Linguine: thin and flat, seen from the side.
9 Lasagna: flat, seen from the side, with a bump in the middle.
Judge only the central galaxy. Do not run any commands; just look at the images.
The images after the reference are, in order: {codes}.
Answer with ONLY one JSON object per line, one line per image, no other text:
{{"code":"R001","label":7,"second":6,"confidence":2,"reason":"<=15 words"}}
confidence: 1 guess, 2 fairly sure, 3 certain. "second" is your next most likely class."""


def run(pass_id="p1"):
    codes = sorted(p.stem for p in B.glob("R[0-9]*.png"))
    RAW.mkdir(exist_ok=True)
    for k in range(0, len(codes), BATCH):
        part = codes[k:k + BATCH]; out = RAW / f"{pass_id}_{part[0]}.jsonl"
        if out.exists() and len(parse(out)) == len(part): continue
        for attempt in range(3):
            with tempfile.TemporaryDirectory() as t:
                t = Path(t); shutil.copy(B / "REFERENCE_class_examples.png", t / "reference.png")
                imgs = [t / "reference.png"]
                for c in part: shutil.copy(B / f"{c}.png", t / f"{c}.png"); imgs.append(t / f"{c}.png")
                cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", str(t),
                       "-o", str(t / "last.txt")] + sum([["-i", str(i)] for i in imgs], []) + ["--", PROMPT.format(codes=", ".join(part))]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                txt = (t / "last.txt").read_text() if (t / "last.txt").exists() else ""
            rows = [x for x in parse_text(txt) if x.get("code") in part]
            if len({x["code"] for x in rows}) == len(part):
                out.write_text("\n".join(json.dumps(x) for x in rows) + "\n"); print("ok", part[0], flush=True); break
            print("retry", part[0], r.returncode, r.stderr[-300:], flush=True); time.sleep(10)


def parse_text(txt):
    rows = []
    for m in re.finditer(r"\{[^{}]*\}", txt):
        try: rows.append(json.loads(m.group(0)))
        except json.JSONDecodeError: pass
    return rows


def parse(p): return parse_text(p.read_text())


def score():
    key = pd.read_csv(O / "private/KEY.csv")
    for pid in sorted({p.name.split("_")[0] for p in RAW.glob("*.jsonl")}):
        r = pd.DataFrame([x for p in sorted(RAW.glob(f"{pid}_*.jsonl")) for x in parse(p)]).drop_duplicates("code")
        m = key.merge(r, on="code"); m["agree_label"] = m.label_x.eq(m.label_y); m["agree_model"] = m.pred.eq(m.label_y)
        m["label_in_top2"] = m.label_x.eq(m.label_y) | m.label_x.eq(m.second)
        m.to_csv(O / f"private/joined_{pid}.csv", index=False)
        g = m.groupby("stratum").agg(n=("code", "size"), rater_eq_label=("agree_label", "mean"), rater_eq_model=("agree_model", "mean"),
                                     label_in_top2=("label_in_top2", "mean"), mean_conf=("confidence", "mean")).round(3)
        print(pid, len(m)); print(g.to_string()); g.to_csv(O / f"summary_{pid}.csv")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
