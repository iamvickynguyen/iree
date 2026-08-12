# Stage 9: Dynamic vs. Static Shapes

Source: `09_capture_dynamic.py` (re-runs stages 1 and 3 with a dynamic batch
dim), `09a_fx_graph_dynamic.txt`, `09b_initial_mlir_dynamic.mlir`,
`09c_dynamic.vmfb`. Model unchanged (`TinyMLP`); only `x`'s batch dim (32)
is marked dynamic via `torch.export.Dim("batch", min=1, max=1024)` and
`dynamic_shapes={"x": {0: batch}}`.

## FX graph: no structural change

`09a_fx_graph_dynamic.txt` has the same 4 ops (`linear`, `relu`, `linear`)
as the static `01_fx_graph.txt`. The only difference is in the type
annotations:
```
def forward(self, p_fc1_weight: "f32[32, 64]", ..., x: "f32[s77, 64]"):
```
`x`'s first dimension becomes a symbolic `s77` instead of a concrete `32`.
`torch.export` also emits a `Range constraints: {s77: VR[1, 1024]}` entry
(empty in the static case) recording the `Dim(min=1, max=1024)` bound.

## Initial MLIR: `?` replaces the batch dimension

Diffing `03_initial_mlir.mlir` against `09b_initial_mlir_dynamic.mlir`,
every tensor type with `x`'s batch dim flips from a literal `32` to `?`:

```diff
- func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32>
+ func.func @main(%arg0: !torch.vtensor<[?,64],f32>) -> !torch.vtensor<[?,16],f32>

- %2 = torch.aten.linear %arg0, %0, %1 : ... -> !torch.vtensor<[32,32],f32>
+ %2 = torch.aten.linear %arg0, %0, %1 : ... -> !torch.vtensor<[?,32],f32>
```
Weight/bias tensors stay fully static (`32x64`, `16x32`, etc.) since only
the batch dimension of the *input* was declared dynamic — the model's
parameters never had a symbolic dimension to begin with.

## Shape-computation ops appear only in the dynamic case

Diffing the full `--mlir-print-ir-after-all` trace, the static pipeline
never emits a `tensor.dim` op anywhere (every shape is a compile-time
constant, so the compiler just uses `arith.constant`). The dynamic
pipeline emits real shape queries at every stage from dispatch-region
formation onward, e.g.:
```mlir
%dim = tensor.dim %0, %c0 : tensor<?x64xf32>
%dim_0 = tensor.dim %cast, %c1 : tensor<64x32xf32>
```
These feed the dispatch workgroup-count computation
(`iree_tensor_ext.dispatch.workgroup_count_from_slice`) and the tile-loop
trip counts, since the number of workgroups/tiles along the batch
dimension can no longer be baked in as a constant.

## One shape-polymorphic binary — no recompilation

`iree-compile` on `09b_initial_mlir_dynamic.mlir` produces a single
`09c_dynamic.vmfb` (`iree-compile ... -o 09c_dynamic.vmfb`, no per-shape
flags). That one binary was run against three different batch sizes
without touching the compiler again:

```
iree-run-module --module=09c_dynamic.vmfb ... --input=8x64xf32=@input_x8.bin    # batch=8
iree-run-module --module=09c_dynamic.vmfb ... --input=100x64xf32=@input_x100.bin # batch=100
iree-run-module --module=09c_dynamic.vmfb ... --input=32x64xf32=@input_x.bin     # batch=32
```
All three ran to completion (`EXEC @main` / `result[0]: hal.buffer_view`),
confirming the compiled executable's tiling/loop logic is genuinely
parametric over the batch size — it computes trip counts from the runtime
buffer's shape via the `tensor.dim`-derived logic above, rather than
having one fixed loop bound baked into the machine code.

**This is IREE's default behavior for a `torch.export.Dim`-marked axis on
CPU codegen** — it is not a special mode that had to be requested. Note
this is *not* the same guarantee for every shape-dynamism scenario in
general (e.g. some fusion/layout decisions elsewhere in IREE can be
shape-sensitive enough to specialize), but for this model, on `llvm-cpu`,
a single compiled artifact handled arbitrary batch sizes.

## Contrast with a JIT-style runtime (e.g. vLLM)

A JIT-based serving runtime that buckets or recompiles per shape (common
for GPU kernels tuned per input size) pays a compile/specialization cost
the first time a new shape is seen, and typically only within a small,
pre-registered set of shape buckets. IREE's ahead-of-time compiled
`.vmfb` here pays no such cost at all for previously-unseen batch sizes
within the declared `Dim` bounds (`[1, 1024]`) — the shape polymorphism is
resolved once, at compile time, into loop/workgroup-count logic that reads
the actual runtime shape. The tradeoff is the opposite direction: IREE's
generic dynamic-shape codegen cannot apply shape-specific optimizations
(e.g. a kernel hand-tuned for exactly batch=8) the way a JIT bucketing
approach can — dynamic-shape kernels here are effectively "the same loop
nest, with trip counts read from `tensor.dim` at runtime" rather than
"the fully-unrolled/specialized kernel for this exact shape."
