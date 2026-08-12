import sys
import torch
from model import get_model_and_inputs

model, example_inputs = get_model_and_inputs()

exported = torch.export.export(model, example_inputs)

out_path = sys.argv[1] if len(sys.argv) > 1 else "01_fx_graph.txt"
with open(out_path, "w") as f:
    f.write("=== torch.export.export(model, example_inputs) ===\n\n")
    f.write("--- graph_module.graph (tabular) ---\n")
    import io
    buf = io.StringIO()
    orig_stdout = sys.stdout
    sys.stdout = buf
    try:
        exported.graph_module.graph.print_tabular()
    finally:
        sys.stdout = orig_stdout
    f.write(buf.getvalue())
    f.write("\n\n--- exported.graph_module (printed module) ---\n")
    f.write(str(exported.graph_module))
    f.write("\n\n--- exported program (full ExportedProgram repr) ---\n")
    f.write(str(exported))

print(f"wrote {out_path}")
