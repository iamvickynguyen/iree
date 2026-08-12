# IREE Compilation Pipeline: PyTorch → Compiled Binary → Runtime Execution

## Setup and version note

- **Repo checked out**: `18c3da6eaab13e4a972d6fcb93bb3f183e490046` (this
  working copy of `iree`, no local build directory existed).
- **Compiler actually used**: `iree-base-compiler`/`iree-base-runtime`/
  `iree-turbine` installed via `pip` into a scratch venv, since building
  from source (LLVM + IREE) was judged too slow for this exercise —
  **`iree-compile` reports version `3.11.0rc20260316 @
  e4a3b0405d7d23554da26403658d0e8c3c5ecf25`, LLVM `23.0.0git`**, a
  *different* commit than the repo's checkout. Pass names/flags below are
  what that pip build actually emits; if you re-run this against the
  exact `18c3da6` source build, some internal pass names could differ
  slightly (none of the major stage boundaries are expected to move, but
  exact pass-list ordering could).
- **Model**: `TinyMLP` in `model.py` — `Linear(64,32) → ReLU → Linear(32,16)`,
  batch 32 (`torch<2,3,4>` style 2-layer MLP with ReLU, per the exercise's
  "genuinely simple model" requirement).
- **Backend**: `--iree-hal-target-backends=llvm-cpu` throughout (the
  `local-sync` HAL driver at runtime).

All 9 stage artifacts are captured from one real `iree-compile` invocation
with `--mlir-print-ir-after-all --mlir-print-ir-before-all`
(`full_pipeline_dump.mlir`, 1228 total pass-boundary dumps across 146K
lines) — every snippet below is a real slice of that dump, not a
paraphrase.

---

## Stage 1 — Model capture (FX graph)

File: `01_fx_graph.txt` (script: `01_capture_fx.py`).

`torch.export.export(model, example_inputs)` traces the model into an
`ExportedProgram` whose `graph_module.graph` is a flat, data-free
operation list — 3 real ops (`aten.linear`, `aten.relu`, `aten.linear`)
plus 5 placeholders (4 weight tensors + the input `x`):

```
opcode         name          target               args
-------------  ------------  -------------------  --------------------------------
placeholder    p_fc1_weight  p_fc1_weight         ()
placeholder    x             x                    ()
call_function  linear        aten.linear.default  (x, p_fc1_weight, p_fc1_bias)
call_function  relu          aten.relu.default    (linear,)
call_function  linear_1      aten.linear.default  (relu, p_fc2_weight, p_fc2_bias)
output         output        output               ((linear_1,),)
```
This is purely "operations + data flow" — no MLIR dialect involved yet.

## Stage 2 — Weights vs. inputs

File: `02_weights_vs_inputs.md`.

`ExportedProgram.graph_signature` tags each placeholder `PARAMETER` (comes
from `state_dict`) or `USER_INPUT` (comes from `example_inputs`).
`iree.turbine.aot.export()` turns every `PARAMETER` into MLIR constant
data — but picked *two different* embedding strategies in the same
module, keyed on tensor size:

```mlir
// fc1.weight (2048 elements) — promoted to a named global:
util.global private @__auto.constant_32_64_torch.float32 =
    dense_resource<__auto.constant_32_64_torch.float32> : tensor<32x64xf32>

// fc1.bias (32 elements) — stays inline, no indirection:
%1 = torch.vtensor.literal(dense_resource<torch_tensor_32_torch.float32>
     : tensor<32xf32>) : !torch.vtensor<[32],f32>
```
Meanwhile `x` (the activation) appears *only* as `func.func @main`'s
argument — no data for it exists anywhere in the compiled module.

## Stage 3 — Initial MLIR

File: `03_initial_mlir.mlir`.

Immediately after import, the module is still in **`torch` dialect** (not
`stablehlo`/`linalg` — the PyTorch frontend path via `torch-mlir` lands in
`torch` dialect first):
```mlir
func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32> {
  %2 = torch.aten.linear %arg0, %0, %1 : ... -> !torch.vtensor<[32,32],f32>
  %3 = torch.aten.relu %2 : !torch.vtensor<[32,32],f32> -> !torch.vtensor<[32,32],f32>
  ...
}
```

## Stage 4 — Mid-level optimization: operator lowering + tiling

Files: `04a_operator_lowering.mlir`, `04b_tiling.mlir`.

**Operator lowering** (`convert-torch-to-linalg`, real pass name in this
build — the exercise's guessed `--iree-flow-*`/`--iree-codegen-*` flag
names don't exist as separate CLI flags; these run automatically inside
`iree-compile`'s built-in pipeline, not as user-facing flags): `torch.aten.mm`
+ `torch.aten.add.Tensor` decompose into `linalg.matmul` + a
`linalg.generic` doing bias-add and ReLU fused into one op:
```mlir
%7 = linalg.matmul indexing_maps = [...] ins(%3, %4 : ...) outs(%6 : tensor<32x32xf32>) -> tensor<32x32xf32>
%8 = linalg.generic {...} ins(%7, %cst : tensor<32x32xf32>, tensor<32xf32>) outs(%5 : ...) {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %9 = arith.addf %in, %in_1 : f32
    %10 = arith.cmpf ugt, %9, %cst_0 : f32
    %11 = arith.select %10, %9, %cst_0 : f32   // this *is* the fused ReLU
    linalg.yield %11 : f32
}
```

**Tiling** happens in two separate passes: `TileAndDistributeToWorkgroupsUsingForallOpPass`
(splits the 32-row matmul into workgroup-level `scf.forall` tiles, e.g.
`step (8)` chunks of the batch dim), then `LLVMCPUTilePass` (further tiles
each workgroup's slice down toward vector-register-sized tiles).

**Quantization**: not attempted. Per the exercise's own instruction, IREE
has no native block-floating-point support, and adding a quantized
variant of a 2-op MLP wouldn't exercise anything the fusion/tiling stages
above don't already show — so no `04c_quantization.mlir` was produced.
This is a deliberate omission, not a skipped step.

## Stage 5 — Bufferization

File: `05_bufferization.mlir`.

`IREEComprehensiveBufferizePass` converts every SSA `tensor` value to a
`memref`, and dispatch-tensor loads/stores become `hal.interface.binding.subspan`
+ `memref.subview`:
```diff
- scf.forall (...) -> tensor<32x16xf32> { ... scf.yield %11 : tensor<8x16xf32> ... }
+ %2 = hal.interface.binding.subspan ... : memref<32x64xf32, #hal.descriptor_type<storage_buffer>>
+ %3 = hal.interface.binding.subspan ... : memref<32x64xf32, strided<[64, 1], offset: ?>, ...>
+ scf.forall (%arg0) = (0) to (32) step (8) {
+   %subview = memref.subview %4[%arg0, 0] [8, 32] [1, 1] : memref<32x32xf32,...> to memref<8x32xf32,...>
```
No explicit in-place-alias annotations are needed beyond the `subview`s —
`llvm-cpu`'s buffers are just plain host memory here.

## Stage 6 — Memory allocation and scheduling

File: `06_memory_alloc_schedule.mlir`.

At the **Stream** dialect level, `ScheduleAllocationPass` turns implicit
`stream.async.execute` results into explicit `stream.resource.alloca` +
`stream.cmd.execute` pairs:
```mlir
%result, %result_timepoint = stream.resource.alloca uninitialized ... => !stream.resource<external>{%c2048} => !stream.timepoint
%result_2, %result_timepoint_3 = stream.resource.alloca uninitialized ... => !stream.resource<transient>{%3#0} => !stream.timepoint
```
one `alloca` for the transient inter-matmul buffer, one for the final
output. At the **codegen** level, `HoistStaticallyBoundAllocationsPass`
pulls any fixed-size `memref.alloca`s out of loop bodies so they're
allocated once, not per-iteration.

**Limitation, as anticipated**: `llvm-cpu` shows no hardware-managed
double buffering or explicit SRAM staging — `stream.async.dispatch`
calls here run sequentially (`dispatch_0` → barrier → `dispatch_1`,
data-dependent), with zero concurrency to schedule. A GPU/accelerator
backend with real on-chip scratch memory would show `ScheduleConcurrencyPass`
actually finding independent work to overlap, and explicit staging-buffer
management this CPU path has no reason to do.

## Stage 7 — Final codegen + binary

Files: `07_final_codegen.mlir`, `07b_vmfb_contents.txt`.

The last MLIR-native form is vector/memref dialect right before
`ConvertToLLVMPass`; after it, everything is **`llvm` dialect within
MLIR**:
```diff
- %157 = llvm.getelementptr inbounds|nuw %153[%156] : (!llvm.ptr, i64) -> !llvm.ptr, f32
+ llvm.func @main$async_dispatch_0_matmul_32x32x64_f32(%arg0: !llvm.ptr {llvm.align = 16 : i64, ...}, ...) -> i32 {
    llvm.mlir.global private constant @__constant_32xf32(dense_resource<...> : tensor<32xf32>) ...
```
`iree-dump-module full_compile.vmfb` (`07b_vmfb_contents.txt`) confirms
the compiled `.vmfb` holds: 3 exported VM functions (`main$async`, `main`,
`__init`), one embedded `embedded-elf-x86_64` executable object (5000
bytes — the real compiled machine code for both dispatches), and one
10240-byte `.rodata` blob holding all four weight tensors flattened
in-place.

## Stage 8 — Runtime execution

File: `08_runtime_execution.md` (scripts: `08_run_and_verify.py`).

Loop: `.vmfb` loaded into a `VmModule` → `__init` picks the `local-sync`
HAL device, creates the `!hal.executable` from the embedded ELF, imports
the embedded weight `.rodata` into a `!hal.buffer` → `main$async` calls
`hal.device.queue.alloca` twice (transient + output buffers, matching
stage 6's plan exactly) → submits the prebuilt command buffer via
`hal.device.queue.execute.indirect` → wraps the result in a
`!hal.buffer_view` and returns it.

Verified numerically against eager PyTorch:
```
torch  output shape: (32, 16)
iree   output shape: (32, 16)
max abs diff: 1.7881393e-07
allclose (rtol=1e-4, atol=1e-5): True
```

## Stage 9 — Dynamic vs. static shapes

Files: `09a_fx_graph_dynamic.txt`, `09b_initial_mlir_dynamic.mlir`,
`09_dynamic_vs_static.md`.

Marking `x`'s batch dim dynamic (`torch.export.Dim("batch", min=1,
max=1024)`) turns every batch-carrying tensor type from `32` to `?`:
```diff
- func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32>
+ func.func @main(%arg0: !torch.vtensor<[?,64],f32>) -> !torch.vtensor<[?,16],f32>
```
and, from dispatch-region formation onward, introduces `tensor.dim`
shape-query ops that are completely absent from the static trace:
```mlir
%dim = tensor.dim %0, %c0 : tensor<?x64xf32>
```
Crucially: **one compiled `09c_dynamic.vmfb`** ran successfully against
batch sizes 8, 32, and 100 with no recompilation — genuine shape
polymorphism, not shape specialization.

---

## Final answers

### What's actually inside the compiled binary?

A `.vmfb` is a FlatBuffer container holding three layers: (1) a small VM
bytecode module (here: ~2.5KB) that does buffer allocation/fence
management/dispatch scheduling — no math; (2) one embedded native
executable per target backend (here: one `embedded-elf-x86_64` ELF object,
5000 bytes, containing the actual LLVM-compiled machine code for both
matmul dispatches); (3) embedded constant data — all four weight tensors,
baked in as raw bytes (10240 bytes total), since this model used no
external parameter file. Function signatures are recoverable from the
bytecode disassembly (`hal.buffer_view.assert` calls encode expected
shape/dtype).

### How does the runtime use it?

`.vmfb` is loaded as a `VmModule` → the module's `__init` picks a HAL
device/driver, creates the executable from the embedded ELF, and imports
embedded weights into device buffers → invoking `main` triggers
`main$async`, which allocates the exact transient/output buffers
`ScheduleAllocationPass` computed at compile time, submits a prebuilt
command buffer that dispatches the compiled kernels in dependency order
with explicit barriers, and returns a `!hal.buffer_view` wrapping the
result. Every step that could be decided at compile time (buffer sizes,
dispatch order, barrier placement) was — the runtime just executes a
precomputed plan.

### How does static vs. dynamic shape handling differ?

Static shapes let every pass fold shapes to constants — no `tensor.dim`
ops anywhere, no runtime shape queries, loop trip counts are literal
integers. Marking a dimension dynamic (`torch.export.Dim`) doesn't change
which passes run; it just makes those same passes emit shape-query ops
(`tensor.dim`) that get threaded through workgroup-count and tile-loop
computations, instead of constant-folding them away. The result is
**one shape-polymorphic compiled binary**, verified here to run
batch sizes 8/32/100 without recompilation — unlike a JIT-style runtime
that buckets/recompiles per observed shape, IREE resolves the
dynamism entirely at compile time into runtime-shape-reading logic, at
the cost of losing shape-specific optimization opportunities a
per-shape-specialized kernel could exploit.
