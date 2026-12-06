"""Build the delivery notebooks in src/final/ from the percent-format sources in this folder.

Usage: python src/final/_build/build.py [--force] [notebook ...]
Without names every notebook is built. A notebook that already contains outputs (an executed run) is skipped
unless --force is given, so a rebuild can never silently wipe executed results.
Cells are separated by '# %%' (code) and '# %% [markdown]' (markdown). Placeholders {NAME} are filled per notebook.
"""
import json
import re
from pathlib import Path

import nbformat

import sys

HERE = Path(__file__).resolve().parent
FORCE = "--force" in sys.argv
ONLY = {a for a in sys.argv[1:] if not a.startswith("--")}
OUT = HERE.parent


def cells(source):
    out = []
    for block in re.split(r"^# %%", source, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        body = body.strip("\n")
        if head.strip() == "[markdown]":
            out.append(nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())))
        else:
            out.append(nbformat.v4.new_code_cell(body))
    return out


def render(template, values):
    for k, v in values.items():
        template = template.replace("<<" + k + ">>", str(v))
    left = sorted(set(re.findall(r"<<[A-Z_]+>>", template)))
    assert not left, f"unfilled placeholders: {left}"
    return template


def write(name, source):
    if ONLY and name not in ONLY:
        return
    if (OUT / name).exists() and not FORCE and any(c.get("outputs") for c in nbformat.read(OUT / name, 4).cells):
        print("skip (already executed, use --force):", name)
        return
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = cells(source)
    for i, cell in enumerate(nb.cells):  # deterministic ids: rebuilding does not churn the files
        cell.id = f"cell-{i:02d}"
    nbformat.validate(nb)
    nbformat.write(nb, OUT / name)
    print("wrote", OUT / name, len(nb.cells), "cells")


LOGPOLAR_DOC = ("Each 256×256 image is resampled on a **224×224 log-polar grid** centred on the image centre "
                "(rows: radius log-spaced from 1.5 to 128 px; columns: angle 0–2π; bilinear per channel). "
                "Rotating the galaxy becomes a circular shift along the angle axis and mirroring becomes an angle "
                "reversal; spiral arms become roughly straight slanted traces, whose slope relates to the winding "
                "(tight vs loose spirals are a frequent confusion, classes 6/7). Training therefore uses a random "
                "circular shift + random flip, and TTA uses the 4 shifts of 90° × 2 flips.")
CART_DOC = ("The full 256×256 image is resized to **224×224** (bicubic), the resolution the backbone was "
            "pre-trained at. No crop: galaxies are centred and the border carries context.")

CONVNEXT = {
    "03_member_convnext_t_logpolar.ipynb": dict(
        title="Member LP: log-polar DINOv3 ConvNeXt-Tiny", name="lp_convnext_t_logpolar", backbone="ConvNeXt-Tiny",
        depths=(3, 3, 9, 3), dims=(96, 192, 384, 768), weights_file="convnext_tiny.dinov3_lvd1689m.model.safetensors",
        view="logpolar", oof_arm="lp", oof_seeds=(42, 43, 44), ref_folder="final_lp_20261201", orig_seeds=(42, 43, 44),
        role="**Role:** the *LP* member (3 seeds) of **both** final submissions: S-next-12 "
             "(0.35·HP6 + 0.65·mean(LP, B, L, LPL)) and W6-ViTL14 (0.35·mean(HP6, ViT-L) + 0.65·mean(LP, B, L)). "
             "The log-polar view replaced the plain ConvNeXt-Tiny in the ensemble because it adds a "
             "geometrically different view of the same galaxies (diversity), not because it is the strongest model alone."),
    "04_member_convnext_b.ipynb": dict(
        title="Member B: DINOv3 ConvNeXt-Base", name="b_convnext_b", backbone="ConvNeXt-Base",
        depths=(3, 3, 27, 3), dims=(128, 256, 512, 1024), weights_file="convnext_base.dinov3_lvd1689m.model.safetensors",
        view="cartesian", oof_arm="cnb", oof_seeds=(42, 43), ref_folder="final_cnb_20261130", orig_seeds=(42, 43),
        role="**Role:** the *B* member (2 seeds) of **both** final submissions: S-next-12 "
             "(0.35·HP6 + 0.65·mean(LP, B, L, LPL)) and W6-ViTL14 (0.35·mean(HP6, ViT-L) + 0.65·mean(LP, B, L))."),
    "05_member_convnext_l.ipynb": dict(
        title="Member L: DINOv3 ConvNeXt-Large", name="l_convnext_l", backbone="ConvNeXt-Large",
        depths=(3, 3, 27, 3), dims=(192, 384, 768, 1536), weights_file="convnext_large.dinov3_lvd1689m.model.safetensors",
        view="cartesian", oof_arm="cnl", oof_seeds=(42, 43, 44), ref_folder="final_cnl_20261130", orig_seeds=(42, 43, 44),
        role="**Role:** the *L* member (3 seeds) of **both** final submissions: S-next-12 "
             "(0.35·HP6 + 0.65·mean(LP, B, L, LPL)) and W6-ViTL14 (0.35·mean(HP6, ViT-L) + 0.65·mean(LP, B, L))."),
    "06_member_convnext_l_logpolar.ipynb": dict(
        title="Member LPL: log-polar DINOv3 ConvNeXt-Large", name="lpl_convnext_l_logpolar", backbone="ConvNeXt-Large",
        depths=(3, 3, 27, 3), dims=(192, 384, 768, 1536), weights_file="convnext_large.dinov3_lvd1689m.model.safetensors",
        view="logpolar", oof_arm="lpl", oof_seeds=(42, 43, 44), ref_folder="final_lpl_20261201", orig_seeds=(42, 43, 44),
        role="**Role:** the *LPL* member (3 seeds), used only in the final submission **S-next-12** "
             "(0.35·HP6 + 0.65·mean(LP, B, L, LPL)). It combines the strongest backbone with the log-polar view."),
}


def build_convnext():
    src = (HERE / "convnext_member.py").read_text()
    for name, m in CONVNEXT.items():
        member = dict(name=m["name"], backbone=m["backbone"], depths=list(m["depths"]), dims=list(m["dims"]),
                      weights_file=m["weights_file"], view=m["view"], fit_seed=42, oof_arm=m["oof_arm"],
                      oof_seeds=list(m["oof_seeds"]), ref_folder=m["ref_folder"], orig_seeds=list(m["orig_seeds"]), ref_seed=42)
        values = dict(
            TITLE=m["title"], ROLE=m["role"], BACKBONE_LONG=m["backbone"], WEIGHTS_FILE=m["weights_file"],
            VIEW_LONG="log-polar" if m["view"] == "logpolar" else "cartesian (resized)",
            VIEW_DOC=LOGPOLAR_DOC if m["view"] == "logpolar" else CART_DOC,
            MEMBER_DICT=json.dumps(member), FIT_SEED=42, REF_SEED=42, SUBSET=2048,
            ORIG_SEEDS=", ".join(map(str, m["orig_seeds"])), OOF_SEEDS=", ".join(map(str, m["oof_seeds"])),
            SUMMARY=("This notebook contains the complete training code of the member and executes its final fit; "
                     "Section 5 reports its strict out-of-fold weighted F1 (per seed and seed bag), and Section 6 shows that the "
                     "inference code reproduces the submitted member probabilities and how closely the re-trained model agrees "
                     "with the submitted one. The way the members are combined is in `07_final_ensembles.ipynb`."))
        write(name, render(src, values))


def build_simple():
    for src, name in (("data_prep.py", "00_data_preparation.ipynb"), ("hp6_member.py", "01_member_hp6_dinov2_vitb.ipynb"), ("vitl_member.py", "02_member_vitl14_kaggle.ipynb"), ("ensemble.py", "07_final_ensembles.ipynb"), ("report_benchmarks.py", "08_report_benchmarks.ipynb")):
        write(name, render((HERE / src).read_text(), {}))


if __name__ == "__main__":
    build_convnext()
    build_simple()
