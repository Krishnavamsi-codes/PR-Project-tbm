"""Executes the notebook's code cells in-process (no Jupyter kernel needed) and stores the outputs
(stdout, last-expression tables, figures) inside the .ipynb, so that it opens with results.
    python notebook/execute_notebook.py Earthquake_Damage_PR.ipynb [out.ipynb]
(In Jupyter itself the notebook runs normally with Kernel -> Restart & Run All.)"""
import ast
import base64
import contextlib
import io
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else path
nb = nbformat.read(path, 4)
ns = {"__name__": "__main__"}
count = 0
t00 = time.time()
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    count += 1
    c.execution_count = count
    c.outputs = []
    buf = io.StringIO()
    tree = ast.parse(c.source)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, f"<cell {i}>", "exec"), ns)
        res = eval(compile(last, f"<cell {i}>", "eval"), ns) if last is not None else None
    txt = buf.getvalue()
    if txt:
        c.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=txt))
    for num in plt.get_fignums():
        b = io.BytesIO()
        plt.figure(num).savefig(b, format="png", dpi=110, bbox_inches="tight")
        c.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": "<Figure>"}))
    plt.close("all")
    if res is not None:
        data = {"text/plain": repr(res)}
        if isinstance(res, pd.DataFrame):
            data["text/html"] = res.to_html()
        c.outputs.append(nbformat.v4.new_output("execute_result", data=data, execution_count=count))
    print(f"cell {i} done in {time.time() - t0:.0f}s", flush=True)
nbformat.write(nb, out)
print(f"written {out} ({time.time() - t00:.0f}s total)")
