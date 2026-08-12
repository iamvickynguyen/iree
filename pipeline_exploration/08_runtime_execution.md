# Stage 8: What's Inside the .vmfb, and How the Runtime Uses It

Source: `07_final_codegen.mlir`, `07b_vmfb_contents.txt`, `08_run_and_verify.py`.

## What's inside `full_compile.vmfb`

`iree-dump-module full_compile.vmfb` (`07b_vmfb_contents.txt`) shows three
layers packed into the flatbuffer container:

1. **VM bytecode module** — 4 exported functions: `main$async` (the real
   entry point, async/fence-based), `main` (sync wrapper most callers use),
   `__init` (module-load-time setup), and an internal init block. Total
   bytecode is tiny (2472 bytes across all functions) because this model
   is just two matmuls — the bytecode only handles buffer allocation,
   dispatch scheduling, and fences; the actual math lives in the compiled
   executable below.
2. **Embedded compiled executable(s)** — one `.rodata` entry (5000 bytes)
   holding an `embedded-elf-x86_64` object file: the actual LLVM-compiled
   machine code for the two dispatch functions
   (`main$async_dispatch_0_matmul_32x32x64_f32`,
   `main$async_dispatch_1_matmul_32x16x32_f32`), produced from the LLVM
   IR shown in `07_final_codegen.mlir`. Small metadata `.rodata` entries
   (`hal.device.id`, `hal.executable.format`, `local*`) tell the runtime
   which HAL driver/format this executable targets.
3. **Embedded weight constants** — one `.rodata` entry, 10240 bytes,
   holding the raw `fc1.weight` + `fc2.weight`/bias/`fc1.bias` tensor
   bytes (the same dialect_resources blobs seen back in
   `03_initial_mlir.mlir`, now flattened into the flatbuffer directly
   rather than referenced externally — this model uses no external
   parameter file).

Function signature/ABI is visible in the disassembly of `module.main$async`:
it takes a `!hal.buffer_view` (the input activation) plus device/fence refs,
and asserts its shape/dtype (`32x64xf32`) before dispatching.

## How the runtime uses it

`08_run_and_verify.py` drives this with `iree.runtime`:

```python
config = ireert.Config("local-sync")          # HAL driver selection
ctx = ireert.SystemContext(config=config)
vm_module = ireert.VmModule.copy_buffer(config.vm_instance, vmfb_data)
ctx.add_vm_module(vm_module)
main = ctx.modules.module["main"]
iree_out = main(x.numpy())
```

Concretely, per the bytecode disassembly:

1. **Load**: the `.vmfb` flatbuffer is parsed into a `VmModule`; `__init`
   runs, which picks a `!hal.device` (here `local-sync`, the synchronous
   CPU HAL driver), creates the `!hal.executable` from the embedded ELF
   blob, and imports the embedded weight `.rodata` into a `!hal.buffer`
   via `hal.allocator.import` (this is the “weights become the compiled
   artifact’s own memory” step — no user code touches weight loading).
2. **Allocate**: `main$async` calls `hal.device.queue.alloca` twice —
   once for the transient intermediate buffer between the two matmuls
   (4096 bytes = 32x32xf32), once for the final output (2048 bytes =
   32x16xf32). This matches the `stream.resource.alloca` calls already
   visible earlier in `06_memory_alloc_schedule.mlir` — the stream-level
   scheduling pass decided exactly what to allocate and when; the VM
   bytecode is just executing that plan at runtime.
3. **Invoke**: `hal.device.queue.execute.indirect` submits the prebuilt
   command buffer (built once in `module.__init`, see the
   `hal.command_buffer.dispatch` calls) which runs both dispatch functions
   back-to-back with an `execution_barrier` between them (dispatch_1
   depends on dispatch_0's output — no parallelism available here, see
   the note on stage 6's lack of concurrency).
4. **Return**: output buffer is wrapped into a `!hal.buffer_view` and
   returned to Python, which converts it back to a NumPy array.

## Correctness check

`08_run_and_verify.py` runs the same input through the eager PyTorch model
and through the compiled `.vmfb`, and compares:

```
torch  output shape: (32, 16)
iree   output shape: (32, 16)
max abs diff: 1.7881393e-07
allclose (rtol=1e-4, atol=1e-5): True
```

The `iree-run-module` CLI reproduces the same values
(`iree-run-module --module=full_compile.vmfb --device=local-sync
--function=main --input=32x64xf32=@input_x.bin`) — **note:** the CLI's
`--input=...@file` expects a *raw* binary blob matching the declared shape/
dtype, not a `.npy` file; passing a `.npy` (which has a ~128-byte header)
silently misaligns the data and corrupts just the first row of output.
`input_x.bin` here was written with `ndarray.tofile()`, not `np.save()`.
