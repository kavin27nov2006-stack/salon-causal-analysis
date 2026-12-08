"""Convert notebook/analysis_source.py (# %% cells) into an executed .ipynb."""
import os, sys, re
import nbformat
from nbclient import NotebookClient

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(root, "notebook", "analysis_source.py"), encoding="utf-8").read()
parts = re.split(r"^# %%(?: \[markdown\])?\n", src, flags=re.M)
heads = re.findall(r"^# %%( \[markdown\])?\n", src, flags=re.M)
nb = nbformat.v4.new_notebook()
for h, body in zip(heads, parts[1:]):
    body = body.rstrip("\n")
    if h:
        nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n"))))
    else:
        nb.cells.append(nbformat.v4.new_code_cell(body))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
if "--no-exec" not in sys.argv:
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": os.path.join(root, "notebook")}}).execute()
out = os.path.join(root, "notebook", "salon_causal_analysis.ipynb")
nbformat.write(nb, out)
print("wrote", out)
