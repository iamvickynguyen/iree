import numpy as np
import torch
import iree.runtime as ireert
from model import get_model_and_inputs

model, example_inputs = get_model_and_inputs()
x = example_inputs[0]

with torch.no_grad():
    torch_out = model(x).numpy()

config = ireert.Config("local-sync")
ctx = ireert.SystemContext(config=config)
with open("full_compile.vmfb", "rb") as f:
    vmfb_data = f.read()
vm_module = ireert.VmModule.copy_buffer(config.vm_instance, vmfb_data)
ctx.add_vm_module(vm_module)

main = ctx.modules.module["main"]
iree_out = main(x.numpy())
iree_out = np.asarray(iree_out)

print("torch  output shape:", torch_out.shape)
print("iree   output shape:", iree_out.shape)
max_abs_diff = np.max(np.abs(torch_out - iree_out))
print("max abs diff:", max_abs_diff)
print("allclose (rtol=1e-4, atol=1e-5):", np.allclose(torch_out, iree_out, rtol=1e-4, atol=1e-5))
