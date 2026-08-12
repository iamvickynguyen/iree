import sys
import torch
import iree.turbine.aot as aot
from model import get_model_and_inputs

model, example_inputs = get_model_and_inputs()

exported_program = torch.export.export(model, example_inputs)

export_output = aot.export(exported_program)

with open("03_initial_mlir.mlir", "w") as f:
    f.write(str(export_output.mlir_module))

print("wrote 03_initial_mlir.mlir")
print("state_dict keys:", list(exported_program.state_dict.keys()))
print("graph_signature inputs:")
for spec in exported_program.graph_signature.input_specs:
    print(" ", spec)
