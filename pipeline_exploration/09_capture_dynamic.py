import sys
import io
import torch
import iree.turbine.aot as aot
from model import TinyMLP, IN_FEATURES

torch.manual_seed(0)
model = TinyMLP().eval()
example_inputs = (torch.randn(32, IN_FEATURES),)

batch = torch.export.Dim("batch", min=1, max=1024)
exported = torch.export.export(
    model, example_inputs, dynamic_shapes={"x": {0: batch}}
)

# 01-equivalent: FX graph
with open("09a_fx_graph_dynamic.txt", "w") as f:
    buf = io.StringIO()
    orig = sys.stdout
    sys.stdout = buf
    try:
        exported.graph_module.graph.print_tabular()
    finally:
        sys.stdout = orig
    f.write(buf.getvalue())
    f.write("\n\n" + str(exported))

# 03-equivalent: initial MLIR
export_output = aot.export(exported)
with open("09b_initial_mlir_dynamic.mlir", "w") as f:
    f.write(str(export_output.mlir_module))

print("wrote 09a_fx_graph_dynamic.txt, 09b_initial_mlir_dynamic.mlir")
