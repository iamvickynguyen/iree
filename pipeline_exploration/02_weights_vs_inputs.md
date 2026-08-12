# Stage 2: How Weights and Inputs Enter the Compiler

Source: `01_capture_fx.py` (`torch.export.export`) + `02_03_capture_import.py`
(`iree.turbine.aot.export`). Model: `TinyMLP` in `model.py`
(`Linear(64,32) -> ReLU -> Linear(32,16)`, batch 32).

## 1. `torch.export.export` separates graph from data

`torch.export.export(model, example_inputs)` returns an `ExportedProgram`
with three separable pieces:

- **`exported_program.graph_module`** — the FX graph (pure operations +
  data-flow, see `01_fx_graph.txt`). No tensor values live here, only
  `placeholder` nodes named `p_fc1_weight`, `p_fc1_bias`, `p_fc2_weight`,
  `p_fc2_bias`, `x`.
- **`exported_program.state_dict`** — the actual weight tensors, keyed by
  their original `nn.Module` attribute path:
  ```
  state_dict keys: ['fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias']
  ```
- **`exported_program.graph_signature`** — the manifest that says which
  graph placeholders are `PARAMETER` (from `state_dict`) vs `USER_INPUT`
  (from `example_inputs`):
  ```
  p_fc1_weight: PARAMETER target='fc1.weight'
  p_fc1_bias:   PARAMETER target='fc1.bias'
  p_fc2_weight: PARAMETER target='fc2.weight'
  p_fc2_bias:   PARAMETER target='fc2.bias'
  x:            USER_INPUT
  ```

So the FX graph itself is data-free; `state_dict` + `graph_signature` are
what let a downstream tool decide "this placeholder is a compiled-in
constant" vs "this placeholder is supplied at runtime."

## 2. How `iree.turbine.aot` binds weights into MLIR

`iree.turbine.aot.export(exported_program)` walks the `graph_signature`,
and for every `PARAMETER` input it embeds the corresponding `state_dict`
tensor as MLIR constant data (see `03_initial_mlir.mlir`). Concretely, two
different embedding strategies show up in the *same* module, keyed on
tensor size:

- **`fc1.weight`** (32x64 = 2048 elements, the largest tensor) is promoted
  to a **`util.global`**:
  ```mlir
  util.global private @__auto.constant_32_64_torch.float32 =
      dense_resource<__auto.constant_32_64_torch.float32> : tensor<32x64xf32>
  ...
  %__auto.constant_32_64_torch.float32 =
      util.global.load @__auto.constant_32_64_torch.float32 : tensor<32x64xf32>
  %0 = torch_c.from_builtin_tensor %__auto.constant_32_64_torch.float32
       : tensor<32x64xf32> -> !torch.vtensor<[32,64],f32>
  ```
- **`fc1.bias`, `fc2.weight`, `fc2.bias`** (32, 512, 16 elements — smaller)
  stay as inline **`torch.vtensor.literal`** ops, no global indirection:
  ```mlir
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_32_torch.float32>
       : tensor<32xf32>) : !torch.vtensor<[32],f32>
  ```

Both forms still carry the raw bytes as an MLIR `dialect_resources` blob
(the big hex strings at the bottom of `03_initial_mlir.mlir`) — the
difference is only whether the constant is addressed indirectly through a
named `util.global` (useful when IREE later wants to swap the value via an
external parameter file) or inlined directly at the use site. Turbine picks
`util.global` once a tensor crosses an internal size threshold; small
constants aren't worth the indirection.

**Runtime inputs** are untouched: `x` (the batch-32 activation tensor)
appears only as a `func.func @main` argument:
```mlir
func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32>
```
No `x` data appears anywhere in `state_dict` or the MLIR module — it's
supplied fresh on every invocation at runtime.

## Summary: compiled-in vs runtime-supplied

| Tensor | Origin | MLIR representation |
|---|---|---|
| `fc1.weight` (32x64) | `state_dict` (PARAMETER) | `util.global` + `util.global.load` |
| `fc1.bias` (32) | `state_dict` (PARAMETER) | inline `torch.vtensor.literal` |
| `fc2.weight` (16x32) | `state_dict` (PARAMETER) | inline `torch.vtensor.literal` |
| `fc2.bias` (16) | `state_dict` (PARAMETER) | inline `torch.vtensor.literal` |
| `x` (32x64) | `example_inputs` (USER_INPUT) | `func.func @main` argument (`%arg0`) |

Weights are baked into the compiled artifact (either as a named global or
an inline literal); only activations cross the runtime ABI boundary.
