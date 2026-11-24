"""Run a small notebook in a fresh project kernel, without data or a network."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat

def main():
    with tempfile.TemporaryDirectory(prefix="an2dl-smoke-") as directory:
        root = Path(directory)
        source = root / "smoke.ipynb"
        book = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
            "import torch, numpy, pandas, sklearn, matplotlib, seaborn\n"
            "assert torch.ones(2).sum().item() == 2\n"
            "print('AN2DL_NOTEBOOK_OK', torch.__version__)\n"
        )])
        nbformat.write(book, source)
        subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
             "--execute", "--ExecutePreprocessor.timeout=90", "--output", "executed.ipynb", str(source)],
            cwd=root, check=True,
        )
        result = json.loads((root / "executed.ipynb").read_text(encoding="utf-8"))
        output = "".join("".join(item.get("text", "")) for item in result["cells"][0]["outputs"])
        assert "AN2DL_NOTEBOOK_OK" in output, output
        print(output.strip())

if __name__ == "__main__":
    main()
