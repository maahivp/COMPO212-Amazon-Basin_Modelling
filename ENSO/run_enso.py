# run the notebook then generate all figures
import json
import os
import sys
import subprocess
from pathlib import Path

folder = Path(__file__).resolve().parent
os.chdir(folder)

def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

notebook = json.loads((folder / "ENSO_Climate_Analysis.ipynb").read_text(encoding="utf-8"))
for i, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] == "code":
        print(f"\nRunning cell {i + 1}...", flush=True)
        exec(compile("".join(cell["source"]), f"notebook cell {i + 1}", "exec"))
for script in ["ENSO_Plots.py", "ENSO_Additional_Analysis.py"]:
    subprocess.run([sys.executable, "-u", script], check=True)
print("All ENSO analysis and figures completed.")
