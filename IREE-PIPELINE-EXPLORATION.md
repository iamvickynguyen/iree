# Instructions for Claude Code: Explore IREE Compilation Pipeline

## Goal
Take a simple model, run it through the IREE compiler, and surface every major
IR lowering stage as human-readable output — from the initial framework graph
capture down to the final compiled binary, plus how the runtime consumes that
binary. The point is to build intuition for what each pass actually does to
the IR, not just to get a working compiled artifact.

## Setup

1. IREE is already cloned locally. Locate the existing clone (check common
   paths or ask if not obvious) and confirm its build state:
   - If it's already built, use that build directly — check for a `build/`
     or `build-release/` directory and confirm `iree-compile` /
     `iree-run-module` binaries exist and run.
   - If it's not built, building from source (rather than pip-installing)
     is actually preferable here, since it gives access to
     `--mlir-print-ir-after-all` and the full internal pass pipeline more
     reliably than the pip package. Follow IREE's own
     `docs/developers/building/` instructions in the cloned repo.
   - Confirm the version/commit with `git log -1` in the repo and note it
     in the final SUMMARY.md, since exact pass names can shift between
     versions.
2. Pick a genuinely simple model so the IR dumps stay readable — do NOT use
   a full LLM. Use one of:
   - A single `torch.nn.Linear` layer, or
   - A 2-layer MLP with a ReLU in between, or
   - A single matmul + bias-add + activation (closest to what we discussed
     re: fusion).
   Keep tensor shapes small (e.g. 32x64) so dumped IR is short enough to
   actually read.

## Stage-by-stage instructions

For each stage below, dump the IR to a separate file so they can be diffed
and compared side by side. Use IREE's `--mlir-print-ir-after-all` and
`--mlir-print-ir-before-all` flags, or the equivalent `iree-compile`
`--mlir-elide-elementsattrs-if-larger` + IR-dumping flags, to capture
intermediate state without truncating.

1. **Model capture (FX graph)**
   - Build the model in PyTorch.
   - Run `torch.export.export(model, example_inputs)` (or `torch.compile`
     with a backend that surfaces the FX graph — `torch._dynamo.explain`
     also works) and print the resulting `graph_module.graph` in tabular
     form (`.graph.print_tabular()`).
   - Save this output as `01_fx_graph.txt`. This is the "operations + data
     flow" view referenced earlier — not yet MLIR.

2. **How weights and inputs enter the compiler**
   - Show how `torch.export`'s `ExportedProgram` separates the graph from
     its `state_dict` (weights) and `example_inputs`.
   - Trace how IREE's PyTorch frontend (`iree.turbine.aot` or
     `shark-turbine`) binds those weights into the MLIR module — look for
     `util.global` ops or similar in the resulting IR that hold weight
     tensors, versus `func.func` arguments that represent runtime inputs.
   - Document this distinction explicitly: which tensors are compiled-in
     constants (weights) vs. which are supplied at runtime (activations/
     inputs). Save as `02_weights_vs_inputs.md`.

3. **Initial lowering into MLIR dialects**
   - Dump the MLIR immediately after import, before any optimization passes
     run (this should be mostly `torch` or `stablehlo`/`linalg` dialect
     depending on the frontend path used).
   - Save as `03_initial_mlir.mlir`.

4. **Mid-level optimization passes**
   - Run IREE's `--iree-hal-target-backends=llvm-cpu` (simplest backend to
     inspect without needing real accelerator hardware) and capture IR
     after each of the following, if IREE exposes them as separable passes:
     - operator lowering / legalization (torch or stablehlo → linalg)
     - tiling passes (`--iree-flow-*` or `--iree-codegen-*` tiling passes —
       check `iree-compile --list-hal-targets` and pass docs for exact
       flag names in the installed version)
     - quantization, if you add a quantized variant of the model
       (`torch.ao.quantization` or IREE's own quant tooling) — note IREE
       does not natively support block floating-point; call this out
       explicitly rather than forcing a fake example
   - Save each as `04a_operator_lowering.mlir`, `04b_tiling.mlir`,
     `04c_quantization.mlir` (only if you actually ran a quantized variant).

5. **Bufferization**
   - Capture IR before and after IREE's bufferization pass
     (`--iree-codegen-*bufferize*`, and the underlying MLIR
     `--one-shot-bufferize` if IREE exposes it).
   - Specifically point out: where SSA tensor values become `memref` types,
     and any explicit alias/in-place-update annotations that appear.
   - Save as `05_bufferization.mlir`.

6. **Memory allocation and scheduling**
   - Capture IR after allocation-related passes (look for
     `--iree-codegen-*allocat*` and any scheduling/pipelining passes for
     the llvm-cpu backend).
   - Note: llvm-cpu won't show hardware-specific scheduling like double
     buffering — call that out as a limitation of using this backend for
     the exercise, and note it would look different on a target with
     explicit on-chip SRAM management.
   - Save as `06_memory_alloc_schedule.mlir`.

7. **Codegen (final lowering)**
   - Capture the final lowered IR just before binary emission (typically
     LLVM IR dialect within MLIR, then real LLVM IR).
   - Then show the actual compiled artifact: run `iree-compile` fully to
     produce a `.vmfb` file, and inspect it with `iree-dump-module` (or
     equivalent introspection tool) to show what's actually inside —
     function signatures, embedded constants/weights, and the compiled
     executable(s).
   - Save the IR as `07_final_codegen.mlir` and the `iree-dump-module`
     output as `07b_vmfb_contents.txt`.

8. **What's in the binary, and how the runtime uses it**
   - Explain what's inside the `.vmfb`: the compiled executable(s) for the
     target backend, embedded weight constants (or references to them if
     externally supplied), and the module's function signature/ABI.
   - Load and run it via `iree.runtime.load_vm_module` or the CLI
     `iree-run-module`, feeding real input data, and confirm output
     correctness against the original PyTorch model's output.
   - Document this loop explicitly: compiled artifact → runtime loads it →
     runtime allocates required buffers → runtime invokes the entry
     function with inputs → runtime returns outputs.
   - Save as `08_runtime_execution.md`.

9. **Dynamic vs. static shapes**
   - Re-run the whole pipeline (or at least steps 1, 3, and 7) with a model
     that has a dynamic batch dimension (`torch.export.Dim` or
     `dynamic_shapes=` argument in `torch.export.export`).
   - Diff the resulting MLIR against the static-shape version — specifically
     look for `?` in tensor shapes (e.g. `tensor<?x64xf32>`) versus fixed
     dims, and any shape-computation ops that appear only in the dynamic
     case.
   - Note whether IREE compiles a single shape-polymorphic binary for this
     case, or whether it would require shape specialization/JIT-style
     recompilation for genuinely varying shapes — check IREE docs for how
     it handles this (this may differ from what a JIT-based runtime like
     vLLM's would do; document the difference if found).
   - Save as `09_dynamic_vs_static.md`.

## Final deliverable

Produce a single `SUMMARY.md` that:
- Walks through the 9 stages in order, one short paragraph each, referencing
  the saved file for that stage.
- Includes one annotated MLIR snippet per stage showing the key structural
  change from the previous stage (not the whole dump — just the delta that
  matters).
- Ends with a short section explicitly answering: "what's actually inside
  the compiled binary" and "how does the runtime use it" and "how does
  static vs dynamic shape handling differ."

## Infographic

Once `SUMMARY.md` is written and grounded in real IR captured from the steps
above, generate a single-page pipeline infographic (SVG preferred, PNG
acceptable) as `10_pipeline_infographic.svg`:
- One box per stage, left to right or top to bottom, in the same 9-stage
  order used throughout.
- Under each box, one short annotation of the key structural change that
  actually happened at that stage in the real dumps (e.g. "SSA tensor →
  memref" at bufferization, "? dims appear" for the dynamic-shape stage) —
  pull these from what was actually observed, not generic descriptions.
- Keep it to one page / one screen — this is meant as a quick visual
  reference to glance at, not a detailed report.

## Constraints
- Keep all example models tiny — this is about the pipeline, not about
  demonstrating a real workload.
- If any pass name/flag doesn't exist in the installed IREE version, note
  that explicitly rather than skipping silently, and find the closest
  equivalent.
- Where IREE doesn't have a direct equivalent to something discussed
  (e.g. block floating-point), say so plainly rather than forcing a
  misleading analogy.
