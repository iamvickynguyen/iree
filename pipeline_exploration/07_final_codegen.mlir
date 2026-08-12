=== BEFORE: IR Dump After LLVMCPUCheckIRBeforeLLVMConversionPass (vector/memref dialect, last MLIR-native form) ===
// -----// IR Dump After LLVMCPUCheckIRBeforeLLVMConversionPass (iree-llvmcpu-check-ir-before-llvm-conversion) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1xf32>
  %c2048 = arith.constant 2048 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %0 = memref.get_global @__constant_32xf32 : memref<32xf32>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32>
  %assume_align = memref.assume_alignment %1, 64 : memref<32x64xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %assume_align_0 = memref.assume_alignment %2, 64 : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32>
  %assume_align_1 = memref.assume_alignment %3, 64 : memref<32x32xf32>
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %4 = arith.muli %workgroup_id_x, %c8 overflow<nsw> : index
  scf.for %arg0 = %c0 to %c8 step %c1 {
    %5 = arith.addi %arg0, %4 : index
    scf.for %arg1 = %c0 to %c32 step %c1 {
      %6 = scf.for %arg2 = %c0 to %c64 step %c4 iter_args(%arg3 = %cst) -> (vector<1xf32>) {
        %13 = vector.load %assume_align_0[%arg1, %arg2] : memref<32x64xf32, strided<[64, 1], offset: ?>>, vector<4xf32>
        %14 = vector.shape_cast %13 : vector<4xf32> to vector<4x1xf32>
        %15 = vector.extract %14[0] : vector<1xf32> from vector<4x1xf32>
        %16 = memref.load %assume_align[%5, %arg2] : memref<32x64xf32>
        %17 = vector.broadcast %16 : f32 to vector<1xf32>
        %18 = vector.fma %15, %17, %arg3 : vector<1xf32>
        %19 = vector.extract %14[1] : vector<1xf32> from vector<4x1xf32>
        %20 = arith.addi %arg2, %c1 : index
        %21 = memref.load %assume_align[%5, %20] : memref<32x64xf32>
        %22 = vector.broadcast %21 : f32 to vector<1xf32>
        %23 = vector.fma %19, %22, %18 : vector<1xf32>
        %24 = vector.extract %14[2] : vector<1xf32> from vector<4x1xf32>
        %25 = arith.addi %arg2, %c2 : index
        %26 = memref.load %assume_align[%5, %25] : memref<32x64xf32>
        %27 = vector.broadcast %26 : f32 to vector<1xf32>
        %28 = vector.fma %24, %27, %23 : vector<1xf32>
        %29 = vector.extract %14[3] : vector<1xf32> from vector<4x1xf32>
        %30 = arith.addi %arg2, %c3 : index
        %31 = memref.load %assume_align[%5, %30] : memref<32x64xf32>
        %32 = vector.broadcast %31 : f32 to vector<1xf32>
        %33 = vector.fma %29, %32, %28 : vector<1xf32>
        scf.yield %33 : vector<1xf32>
      }
      %7 = vector.load %0[%arg1] : memref<32xf32>, vector<1xf32>
      %8 = arith.addf %6, %7 : vector<1xf32>
      %9 = arith.cmpf ugt, %8, %cst : vector<1xf32>
      %10 = arith.select %9, %8, %cst : vector<1xi1>, vector<1xf32>
      %11 = vector.extract %10[0] : f32 from vector<1xf32>
      %12 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%4, %arg0]
      memref.store %11, %assume_align_1[%12, %arg1] : memref<32x32xf32>
    }
  }
  return
}

// -----// IR Dump Before SCFToControlFlowPass (convert-scf-to-cf) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1xf32>
  %c2048 = arith.constant 2048 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %0 = memref.get_global @__constant_32xf32 : memref<32xf32>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32>
  %assume_align = memref.assume_alignment %1, 64 : memref<32x64xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %assume_align_0 = memref.assume_alignment %2, 64 : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32>
  %assume_align_1 = memref.assume_alignment %3, 64 : memref<32x32xf32>
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %4 = arith.muli %workgroup_id_x, %c8 overflow<nsw> : index
  scf.for %arg0 = %c0 to %c8 step %c1 {
    %5 = arith.addi %arg0, %4 : index
    scf.for %arg1 = %c0 to %c32 step %c1 {
      %6 = scf.for %arg2 = %c0 to %c64 step %c4 iter_args(%arg3 = %cst) -> (vector<1xf32>) {
        %13 = vector.load %assume_align_0[%arg1, %arg2] : memref<32x64xf32, strided<[64, 1], offset: ?>>, vector<4xf32>
        %14 = vector.shape_cast %13 : vector<4xf32> to vector<4x1xf32>
        %15 = vector.extract %14[0] : vector<1xf32> from vector<4x1xf32>
        %16 = memref.load %assume_align[%5, %arg2] : memref<32x64xf32>
        %17 = vector.broadcast %16 : f32 to vector<1xf32>
        %18 = vector.fma %15, %17, %arg3 : vector<1xf32>
        %19 = vector.extract %14[1] : vector<1xf32> from vector<4x1xf32>
        %20 = arith.addi %arg2, %c1 : index
        %21 = memref.load %assume_align[%5, %20] : memref<32x64xf32>
        %22 = vector.broadcast %21 : f32 to vector<1xf32>
        %23 = vector.fma %19, %22, %18 : vector<1xf32>
        %24 = vector.extract %14[2] : vector<1xf32> from vector<4x1xf32>
        %25 = arith.addi %arg2, %c2 : index
        %26 = memref.load %assume_align[%5, %25] : memref<32x64xf32>
        %27 = vector.broadcast %26 : f32 to vector<1xf32>
        %28 = vector.fma %24, %27, %23 : vector<1xf32>
        %29 = vector.extract %14[3] : vector<1xf32> from vector<4x1xf32>
        %30 = arith.addi %arg2, %c3 : index
        %31 = memref.load %assume_align[%5, %30] : memref<32x64xf32>
        %32 = vector.broadcast %31 : f32 to vector<1xf32>
        %33 = vector.fma %29, %32, %28 : vector<1xf32>
        scf.yield %33 : vector<1xf32>
      }
      %7 = vector.load %0[%arg1] : memref<32xf32>, vector<1xf32>
      %8 = arith.addf %6, %7 : vector<1xf32>
      %9 = arith.cmpf ugt, %8, %cst : vector<1xf32>
      %10 = arith.select %9, %8, %cst : vector<1xi1>, vector<1xf32>
      %11 = vector.extract %10[0] : f32 from vector<1xf32>
      %12 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%4, %arg0]
      memref.store %11, %assume_align_1[%12, %arg1] : memref<32x32xf32>
    }
  }
  return
}

// -----// IR Dump After CleanupBufferAllocViewPass (iree-codegen-cleanup-buffer-alloc-view) //----- //
func.func @main$async_dispatch_1_matmul_32x16x32_f32() {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c32 = arith.constant 32 : index
  %0 = memref.get_global @__constant_16xf32 : memref<16xf32>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x32xf32>
  %assume_align = memref.assume_alignment %1, 64 : memref<32x32xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32xf32>
  %assume_align_0 = memref.assume_alignment %2, 64 : memref<16x32xf32>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x16xf32>
  %assume_align_1 = memref.assume_alignment %3, 64 : memref<32x16xf32>
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %4 = arith.muli %workgroup_id_x, %c8 overflow<nsw> : index
  scf.for %arg0 = %c0 to %c8 step %c1 {
    %5 = arith.addi %arg0, %4 : index
    scf.for %arg1 = %c0 to %c16 step %c1 {
      %6 = scf.for %arg2 = %c0 to %c32 step %c4 iter_args(%arg3 = %cst) -> (vector<1xf32>) {
        %11 = vector.load %assume_align_0[%arg1, %arg2] : memref<16x32xf32>, vector<4xf32>
        %12 = vector.shape_cast %11 : vector<4xf32> to vector<4x1xf32>
        %13 = vector.extract %12[0] : vector<1xf32> from vector<4x1xf32>
        %14 = memref.load %assume_align[%5, %arg2] : memref<32x32xf32>
        %15 = vector.broadcast %14 : f32 to vector<1xf32>
        %16 = vector.fma %13, %15, %arg3 : vector<1xf32>
        %17 = vector.extract %12[1] : vector<1xf32> from vector<4x1xf32>
        %18 = arith.addi %arg2, %c1 : index
        %19 = memref.load %assume_align[%5, %18] : memref<32x32xf32>
        %20 = vector.broadcast %19 : f32 to vector<1xf32>
        %21 = vector.fma %17, %20, %16 : vector<1xf32>
        %22 = vector.extract %12[2] : vector<1xf32> from vector<4x1xf32>
        %23 = arith.addi %arg2, %c2 : index
        %24 = memref.load %assume_align[%5, %23] : memref<32x32xf32>
        %25 = vector.broadcast %24 : f32 to vector<1xf32>
        %26 = vector.fma %22, %25, %21 : vector<1xf32>
        %27 = vector.extract %12[3] : vector<1xf32> from vector<4x1xf32>
        %28 = arith.addi %arg2, %c3 : index
        %29 = memref.load %assume_align[%5, %28] : memref<32x32xf32>
        %30 = vector.broadcast %29 : f32 to vector<1xf32>
        %31 = vector.fma %27, %30, %26 : vector<1xf32>
        scf.yield %31 : vector<1xf32>
      }
      %7 = vector.load %0[%arg1] : memref<16xf32>, vector<1xf32>
      %8 = arith.addf %6, %7 : vector<1xf32>
      %9 = vector.extract %8[0] : f32 from vector<1xf32>
      %10 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%4, %arg0]
      memref.store %9, %assume_align_1[%10, %arg1] : memref<32x16xf32>
    }
  }
  return
}

// -----// IR Dump Before LLVMCPUCheckIRBeforeLLVMConversionPass (iree-llvmcpu-check-ir-before-llvm-conversion) //----- //
func.func @main$async_dispatch_1_matmul_32x16x32_f32() {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c32 = arith.constant 32 : index
  %0 = memref.get_global @__constant_16xf32 : memref<16xf32>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x32xf32>
  %assume_align = memref.assume_alignment %1, 64 : memref<32x32xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32xf32>
  %assume_align_0 = memref.assume_alignment %2, 64 : memref<16x32xf32>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x16xf32>
  %assume_align_1 = memref.assume_alignment %3, 64 : memref<32x16xf32>
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %4 = arith.muli %workgroup_id_x, %c8 overflow<nsw> : index
  scf.for %arg0 = %c0 to %c8 step %c1 {
    %5 = arith.addi %arg0, %4 : index
    scf.for %arg1 = %c0 to %c16 step %c1 {
      %6 = scf.for %arg2 = %c0 to %c32 step %c4 iter_args(%arg3 = %cst) -> (vector<1xf32>) {
        %11 = vector.load %assume_align_0[%arg1, %arg2] : memref<16x32xf32>, vector<4xf32>
        %12 = vector.shape_cast %11 : vector<4xf32> to vector<4x1xf32>
        %13 = vector.extract %12[0] : vector<1xf32> from vector<4x1xf32>
        %14 = memref.load %assume_align[%5, %arg2] : memref<32x32xf32>
        %15 = vector.broadcast %14 : f32 to vector<1xf32>
        %16 = vector.fma %13, %15, %arg3 : vector<1xf32>
        %17 = vector.extract %12[1] : vector<1xf32> from vector<4x1xf32>
        %18 = arith.addi %arg2, %c1 : index
        %19 = memref.load %assume_align[%5, %18] : memref<32x32xf32>
        %20 = vector.broadcast %19 : f32 to vector<1xf32>
        %21 = vector.fma %17, %20, %16 : vector<1xf32>
        %22 = vector.extract %12[2] : vector<1xf32> from vector<4x1xf32>
        %23 = arith.addi %arg2, %c2 : index
        %24 = memref.load %assume_align[%5, %23] : memref<32x32xf32>
        %25 = vector.broadcast %24 : f32 to vector<1xf32>
        %26 = vector.fma %22, %25, %21 : vector<1xf32>
        %27 = vector.extract %12[3] : vector<1xf32> from vector<4x1xf32>
        %28 = arith.addi %arg2, %c3 : index
        %29 = memref.load %assume_align[%5, %28] : memref<32x32xf32>
        %30 = vector.broadcast %29 : f32 to vector<1xf32>
        %31 = vector.fma %27, %30, %26 : vector<1xf32>
        scf.yield %31 : vector<1xf32>
      }
      %7 = vector.load %0[%arg1] : memref<16xf32>, vector<1xf32>
      %8 = arith.addf %6, %7 : vector<1xf32>
      %9 = vector.extract %8[0] : f32 from vector<1xf32>
      %10 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%4, %arg0]
      memref.store %9, %assume_align_1[%10, %arg1] : memref<32x16xf32>
    }
  }
  return
}

// -----// IR Dump After SCFToControlFlowPass (convert-scf-to-cf) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1xf32>
  %c2048 = arith.constant 2048 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %0 = memref.get_global @__constant_32xf32 : memref<32xf32>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32>
  %assume_align = memref.assume_alignment %1, 64 : memref<32x64xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %assume_align_0 = memref.assume_alignment %2, 64 : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32>
  %assume_align_1 = memref.assume_alignment %3, 64 : memref<32x32xf32>
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %4 = arith.muli %workgroup_id_x, %c8 overflow<nsw> : index
  cf.br ^bb1(%c0 : index)
^bb1(%5: index):  // 2 preds: ^bb0, ^bb8
  %6 = arith.cmpi slt, %5, %c8 : index
  cf.cond_br %6, ^bb2, ^bb9
^bb2:  // pred: ^bb1
  %7 = arith.addi %5, %4 : index
  cf.br ^bb3(%c0 : index)
^bb3(%8: index):  // 2 preds: ^bb2, ^bb7
  %9 = arith.cmpi slt, %8, %c32 : index
  cf.cond_br %9, ^bb4, ^bb8
^bb4:  // pred: ^bb3
  cf.br ^bb5(%c0, %cst : index, vector<1xf32>)
^bb5(%10: index, %11: vector<1xf32>):  // 2 preds: ^bb4, ^bb6
  %12 = arith.cmpi slt, %10, %c64 : index
  cf.cond_br %12, ^bb6, ^bb7
^bb6:  // pred: ^bb5
  %13 = vector.load %assume_align_0[%8, %10] : memref<32x64xf32, strided<[64, 1], offset: ?>>, vector<4xf32>
  %14 = vector.shape_cast %13 : vector<4xf32> to vector<4x1xf32>
  %15 = vector.extract %14[0] : vector<1xf32> from vector<4x1xf32>
  %16 = memref.load %assume_align[%7, %10] : memref<32x64xf32>
  %17 = vector.broadcast %16 : f32 to vector<1xf32>
  %18 = vector.fma %15, %17, %11 : vector<1xf32>
  %19 = vector.extract %14[1] : vector<1xf32> from vector<4x1xf32>
  %20 = arith.addi %10, %c1 : index
  %21 = memref.load %assume_align[%7, %20] : memref<32x64xf32>
  %22 = vector.broadcast %21 : f32 to vector<1xf32>
  %23 = vector.fma %19, %22, %18 : vector<1xf32>
  %24 = vector.extract %14[2] : vector<1xf32> from vector<4x1xf32>
  %25 = arith.addi %10, %c2 : index
  %26 = memref.load %assume_align[%7, %25] : memref<32x64xf32>
  %27 = vector.broadcast %26 : f32 to vector<1xf32>
  %28 = vector.fma %24, %27, %23 : vector<1xf32>
  %29 = vector.extract %14[3] : vector<1xf32> from vector<4x1xf32>
  %30 = arith.addi %10, %c3 : index
  %31 = memref.load %assume_align[%7, %30] : memref<32x64xf32>
  %32 = vector.broadcast %31 : f32 to vector<1xf32>
  %33 = vector.fma %29, %32, %28 : vector<1xf32>
  %34 = arith.addi %10, %c4 : index
  cf.br ^bb5(%34, %33 : index, vector<1xf32>)
^bb7:  // pred: ^bb5
  %35 = vector.load %0[%8] : memref<32xf32>, vector<1xf32>
  %36 = arith.addf %11, %35 : vector<1xf32>
  %37 = arith.cmpf ugt, %36, %cst : vector<1xf32>
  %38 = arith.select %37, %36, %cst : vector<1xi1>, vector<1xf32>
  %39 = vector.extract %38[0] : f32 from vector<1xf32>
  %40 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%4, %5]
  memref.store %39, %assume_align_1[%40, %8] : memref<32x32xf32>
  %41 = arith.addi %8, %c1 : index
  cf.br ^bb3(%41 : index)
^bb8:  // pred: ^bb3
  %42 = arith.addi %5, %c1 : index
  cf.br ^bb1(%42 : index)
^bb9:  // pred: ^bb1
  return
}

// -----// IR Dump Before CanonicalizerPass (canonicalize) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1xf32>
  %c2048 = arith.constant 2048 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %0 = memref.get_global @__constant_32xf32 : memref<32xf32>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32>
  %assume_align = memref.assume_alignment %1, 64 : memref<32x64xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %assume_align_0 = memref.assume_alignment %2, 64 : memref<32x64xf32, strided<[64, 1], offset: ?>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32>
  %assume_align_1 = memref.assume_alignment %3, 64 : memref<32x32xf32>
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %4 = arith.muli %workgroup_id_x, %c8 overflow<nsw> : index
  cf.br ^bb1(%c0 : index)
^bb1(%5: index):  // 2 preds: ^bb0, ^bb8
  %6 = arith.cmpi slt, %5, %c8 : index
  cf.cond_br %6, ^bb2, ^bb9
^bb2:  // pred: ^bb1
  %7 = arith.addi %5, %4 : index
  cf.br ^bb3(%c0 : index)
^bb3(%8: index):  // 2 preds: ^bb2, ^bb7
  %9 = arith.cmpi slt, %8, %c32 : index
  cf.cond_br %9, ^bb4, ^bb8
^bb4:  // pred: ^bb3
  cf.br ^bb5(%c0, %cst : index, vector<1xf32>)
^bb5(%10: index, %11: vector<1xf32>):  // 2 preds: ^bb4, ^bb6
  %12 = arith.cmpi slt, %10, %c64 : index
  cf.cond_br %12, ^bb6, ^bb7
^bb6:  // pred: ^bb5
  %13 = vector.load %assume_align_0[%8, %10] : memref<32x64xf32, strided<[64, 1], offset: ?>>, vector<4xf32>
  %14 = vector.shape_cast %13 : vector<4xf32> to vector<4x1xf32>
  %15 = vector.extract %14[0] : vector<1xf32> from vector<4x1xf32>
  %16 = memref.load %assume_align[%7, %10] : memref<32x64xf32>
  %17 = vector.broadcast %16 : f32 to vector<1xf32>
  %18 = vector.fma %15, %17, %11 : vector<1xf32>
  %19 = vector.extract %14[1] : vector<1xf32> from vector<4x1xf32>
  %20 = arith.addi %10, %c1 : index
  %21 = memref.load %assume_align[%7, %20] : memref<32x64xf32>
  %22 = vector.broadcast %21 : f32 to vector<1xf32>
  %23 = vector.fma %19, %22, %18 : vector<1xf32>
  %24 = vector.extract %14[2] : vector<1xf32> from vector<4x1xf32>
  %25 = arith.addi %10, %c2 : index
  %26 = memref.load %assume_align[%7, %25] : memref<32x64xf32>
  %27 = vector.broadcast %26 : f32 to vector<1xf32>
  %28 = vector.fma %24, %27, %23 : vector<1xf32>
  %29 = vector.extract %14[3] : vector<1xf32> from vector<4x1xf32>
  %30 = arith.addi %10, %c3 : index
  %31 = memref.load %assume_align[%7, %30] : memref<32x64xf32>
  %32 = vector.broadcast %31 : f32 to vector<1xf32>
  %33 = vector.fma %29, %32, %28 : vector<1xf32>
  %34 = arith.addi %10, %c4 : index
  cf.br ^bb5(%34, %33 : index, vector<1xf32>)
^bb7:  // pred: ^bb5
  %35 = vector.load %0[%8] : memref<32xf32>, vector<1xf32>
  %36 = arith.addf %11, %35 : vector<1xf32>
  %37 = arith.cmpf ugt, %36, %cst : vector<1xf32>
  %38 = arith.select %37, %36, %cst : vector<1xi1>, vector<1xf32>
  %39 = vector.extract %38[0] : f32 from vector<1xf32>
  %40 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%4, %5]
  memref.store %39, %assume_align_1[%40, %8] : memref<32x32xf32>
  %41 = arith.addi %8, %c1 : index
  cf.br ^bb3(%41 : index)
^bb8:  // pred: ^bb3
  %42 = arith.addi %5, %c1 : index
  cf.br ^bb1(%42 : index)
^bb9:  // pred: ^bb1
  return
}


=== AFTER: IR Dump After ConvertToLLVMPass (iree-convert-to-llvm) — LLVM dialect within MLIR ===
// -----// IR Dump After ConvertToLLVMPass (iree-convert-to-llvm) //----- //
module attributes {llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-unknown-eabi-elf"} {
  llvm.mlir.global private constant @__constant_32xf32(dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>) {addr_space = 0 : i32, alignment = 64 : i64} : !llvm.array<32 x f32>
  llvm.func @main$async_dispatch_0_matmul_32x32x64_f32(%arg0: !llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef}, %arg1: !llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef}, %arg2: !llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef}) -> i32 {
    %0 = llvm.mlir.constant(0 : i32) : i32
    %1 = llvm.mlir.poison : vector<1xf32>
    %2 = llvm.mlir.constant(3 : i64) : i64
    %3 = llvm.mlir.constant(2 : i64) : i64
    %4 = llvm.mlir.constant(1 : i64) : i64
    %5 = llvm.mlir.constant(0 : i64) : i64
    %6 = llvm.mlir.constant(8 : i64) : i64
    %7 = llvm.mlir.constant(32 : i64) : i64
    %8 = llvm.mlir.constant(true) : i1
    %9 = llvm.mlir.addressof @__constant_32xf32 : !llvm.ptr
    %10 = llvm.mlir.constant(3 : index) : i64
    %11 = llvm.mlir.constant(2 : index) : i64
    %12 = llvm.mlir.constant(dense<0.000000e+00> : vector<1xf32>) : vector<1xf32>
    %13 = llvm.mlir.constant(2048 : index) : i64
    %14 = llvm.mlir.constant(0 : index) : i64
    %15 = llvm.mlir.constant(1 : index) : i64
    %16 = llvm.mlir.constant(32 : index) : i64
    %17 = llvm.mlir.constant(8 : index) : i64
    %18 = llvm.mlir.constant(4 : index) : i64
    %19 = llvm.mlir.constant(64 : index) : i64
    %20 = llvm.getelementptr %9[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<32 x f32>
    %21 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)>
    %22 = llvm.extractvalue %21[10] : !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)> 
    %23 = llvm.load %22 : !llvm.ptr -> !llvm.ptr
    llvm.intr.assume %8 ["align"(%23, %19 : !llvm.ptr, i64)] : i1
    %24 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)>
    %25 = llvm.extractvalue %24[10] : !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)> 
    %26 = llvm.getelementptr %25[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %27 = llvm.load %26 : !llvm.ptr -> !llvm.ptr
    %28 = llvm.mul %13, %6 : i64
    %29 = llvm.udiv %28, %7 : i64
    %30 = llvm.getelementptr %27[%29] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.intr.assume %8 ["align"(%30, %19 : !llvm.ptr, i64)] : i1
    %31 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)>
    %32 = llvm.extractvalue %31[10] : !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)> 
    %33 = llvm.getelementptr %32[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %34 = llvm.load %33 : !llvm.ptr -> !llvm.ptr
    llvm.intr.assume %8 ["align"(%34, %19 : !llvm.ptr, i64)] : i1
    %35 = llvm.load %arg2 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_workgroup_state_v0_t", (i32, i32, i16, i16, i32, ptr, i32)>
    %36 = llvm.extractvalue %35[0] : !llvm.struct<"iree_hal_executable_workgroup_state_v0_t", (i32, i32, i16, i16, i32, ptr, i32)> 
    %37 = llvm.zext %36 : i32 to i64
    %38 = llvm.mul %37, %17 overflow<nsw> : i64
    llvm.br ^bb1(%14 : i64)
  ^bb1(%39: i64):  // 2 preds: ^bb0, ^bb7
    %40 = llvm.icmp "slt" %39, %17 : i64
    llvm.cond_br %40, ^bb2, ^bb8
  ^bb2:  // pred: ^bb1
    %41 = llvm.add %39, %38 : i64
    llvm.br ^bb3(%14 : i64)
  ^bb3(%42: i64):  // 2 preds: ^bb2, ^bb6
    %43 = llvm.icmp "slt" %42, %16 : i64
    llvm.cond_br %43, ^bb4(%14, %12 : i64, vector<1xf32>), ^bb7
  ^bb4(%44: i64, %45: vector<1xf32>):  // 2 preds: ^bb3, ^bb5
    %46 = llvm.icmp "slt" %44, %19 : i64
    llvm.cond_br %46, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    %47 = llvm.getelementptr %27[%29] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %48 = llvm.mul %42, %19 : i64
    %49 = llvm.add %48, %44 : i64
    %50 = llvm.getelementptr %47[%49] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %51 = llvm.load %50 {alignment = 4 : i64} : !llvm.ptr -> vector<4xf32>
    %52 = llvm.extractelement %51[%5 : i64] : vector<4xf32>
    %53 = llvm.insertelement %52, %1[%5 : i64] : vector<1xf32>
    %54 = llvm.extractelement %51[%4 : i64] : vector<4xf32>
    %55 = llvm.insertelement %54, %1[%5 : i64] : vector<1xf32>
    %56 = llvm.extractelement %51[%3 : i64] : vector<4xf32>
    %57 = llvm.insertelement %56, %1[%5 : i64] : vector<1xf32>
    %58 = llvm.extractelement %51[%2 : i64] : vector<4xf32>
    %59 = llvm.insertelement %58, %1[%5 : i64] : vector<1xf32>
    %60 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %61 = llvm.add %60, %44 overflow<nsw, nuw> : i64
    %62 = llvm.getelementptr inbounds|nuw %23[%61] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %63 = llvm.load %62 : !llvm.ptr -> f32
    %64 = llvm.insertelement %63, %1[%0 : i32] : vector<1xf32>
    %65 = llvm.intr.fmuladd(%53, %64, %45) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %66 = llvm.add %44, %15 : i64
    %67 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %68 = llvm.add %67, %66 overflow<nsw, nuw> : i64
    %69 = llvm.getelementptr inbounds|nuw %23[%68] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %70 = llvm.load %69 : !llvm.ptr -> f32
    %71 = llvm.insertelement %70, %1[%0 : i32] : vector<1xf32>
    %72 = llvm.intr.fmuladd(%55, %71, %65) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %73 = llvm.add %44, %11 : i64
    %74 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %75 = llvm.add %74, %73 overflow<nsw, nuw> : i64
    %76 = llvm.getelementptr inbounds|nuw %23[%75] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %77 = llvm.load %76 : !llvm.ptr -> f32
    %78 = llvm.insertelement %77, %1[%0 : i32] : vector<1xf32>
    %79 = llvm.intr.fmuladd(%57, %78, %72) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %80 = llvm.add %44, %10 : i64
    %81 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %82 = llvm.add %81, %80 overflow<nsw, nuw> : i64
    %83 = llvm.getelementptr inbounds|nuw %23[%82] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %84 = llvm.load %83 : !llvm.ptr -> f32
    %85 = llvm.insertelement %84, %1[%0 : i32] : vector<1xf32>
    %86 = llvm.intr.fmuladd(%59, %85, %79) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %87 = llvm.add %44, %18 : i64
    llvm.br ^bb4(%87, %86 : i64, vector<1xf32>)
  ^bb6:  // pred: ^bb4
    %88 = llvm.getelementptr %20[%42] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %89 = llvm.load %88 {alignment = 4 : i64} : !llvm.ptr -> vector<1xf32>
    %90 = llvm.fadd %45, %89 : vector<1xf32>
    %91 = llvm.fcmp "ugt" %90, %12 : vector<1xf32>
    %92 = llvm.select %91, %90, %12 : vector<1xi1>, vector<1xf32>
    %93 = llvm.extractelement %92[%5 : i64] : vector<1xf32>
    %94 = llvm.add %38, %39 : i64
    %95 = llvm.mul %94, %16 overflow<nsw, nuw> : i64
    %96 = llvm.add %95, %42 overflow<nsw, nuw> : i64
    %97 = llvm.getelementptr inbounds|nuw %34[%96] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %93, %97 : f32, !llvm.ptr
    %98 = llvm.add %42, %15 : i64
    llvm.br ^bb3(%98 : i64)
  ^bb7:  // pred: ^bb3
    %99 = llvm.add %39, %15 : i64
    llvm.br ^bb1(%99 : i64)
  ^bb8:  // pred: ^bb1
    llvm.return %0 : i32
  }
}

// -----// IR Dump Before ReconcileUnrealizedCastsPass (reconcile-unrealized-casts) //----- //
module attributes {llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-unknown-eabi-elf"} {
  llvm.mlir.global private constant @__constant_32xf32(dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>) {addr_space = 0 : i32, alignment = 64 : i64} : !llvm.array<32 x f32>
  llvm.func @main$async_dispatch_0_matmul_32x32x64_f32(%arg0: !llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef}, %arg1: !llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef}, %arg2: !llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef}) -> i32 {
    %0 = llvm.mlir.constant(0 : i32) : i32
    %1 = llvm.mlir.poison : vector<1xf32>
    %2 = llvm.mlir.constant(3 : i64) : i64
    %3 = llvm.mlir.constant(2 : i64) : i64
    %4 = llvm.mlir.constant(1 : i64) : i64
    %5 = llvm.mlir.constant(0 : i64) : i64
    %6 = llvm.mlir.constant(8 : i64) : i64
    %7 = llvm.mlir.constant(32 : i64) : i64
    %8 = llvm.mlir.constant(true) : i1
    %9 = llvm.mlir.addressof @__constant_32xf32 : !llvm.ptr
    %10 = llvm.mlir.constant(3 : index) : i64
    %11 = llvm.mlir.constant(2 : index) : i64
    %12 = llvm.mlir.constant(dense<0.000000e+00> : vector<1xf32>) : vector<1xf32>
    %13 = llvm.mlir.constant(2048 : index) : i64
    %14 = llvm.mlir.constant(0 : index) : i64
    %15 = llvm.mlir.constant(1 : index) : i64
    %16 = llvm.mlir.constant(32 : index) : i64
    %17 = llvm.mlir.constant(8 : index) : i64
    %18 = llvm.mlir.constant(4 : index) : i64
    %19 = llvm.mlir.constant(64 : index) : i64
    %20 = llvm.getelementptr %9[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<32 x f32>
    %21 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)>
    %22 = llvm.extractvalue %21[10] : !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)> 
    %23 = llvm.load %22 : !llvm.ptr -> !llvm.ptr
    llvm.intr.assume %8 ["align"(%23, %19 : !llvm.ptr, i64)] : i1
    %24 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)>
    %25 = llvm.extractvalue %24[10] : !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)> 
    %26 = llvm.getelementptr %25[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %27 = llvm.load %26 : !llvm.ptr -> !llvm.ptr
    %28 = llvm.mul %13, %6 : i64
    %29 = llvm.udiv %28, %7 : i64
    %30 = llvm.getelementptr %27[%29] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.intr.assume %8 ["align"(%30, %19 : !llvm.ptr, i64)] : i1
    %31 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)>
    %32 = llvm.extractvalue %31[10] : !llvm.struct<"iree_hal_executable_dispatch_state_v0_t", (i32, i32, i16, i16, i32, i32, i16, i8, i8, ptr, ptr, ptr)> 
    %33 = llvm.getelementptr %32[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %34 = llvm.load %33 : !llvm.ptr -> !llvm.ptr
    llvm.intr.assume %8 ["align"(%34, %19 : !llvm.ptr, i64)] : i1
    %35 = llvm.load %arg2 : !llvm.ptr -> !llvm.struct<"iree_hal_executable_workgroup_state_v0_t", (i32, i32, i16, i16, i32, ptr, i32)>
    %36 = llvm.extractvalue %35[0] : !llvm.struct<"iree_hal_executable_workgroup_state_v0_t", (i32, i32, i16, i16, i32, ptr, i32)> 
    %37 = llvm.zext %36 : i32 to i64
    %38 = llvm.mul %37, %17 overflow<nsw> : i64
    llvm.br ^bb1(%14 : i64)
  ^bb1(%39: i64):  // 2 preds: ^bb0, ^bb7
    %40 = llvm.icmp "slt" %39, %17 : i64
    llvm.cond_br %40, ^bb2, ^bb8
  ^bb2:  // pred: ^bb1
    %41 = llvm.add %39, %38 : i64
    llvm.br ^bb3(%14 : i64)
  ^bb3(%42: i64):  // 2 preds: ^bb2, ^bb6
    %43 = llvm.icmp "slt" %42, %16 : i64
    llvm.cond_br %43, ^bb4(%14, %12 : i64, vector<1xf32>), ^bb7
  ^bb4(%44: i64, %45: vector<1xf32>):  // 2 preds: ^bb3, ^bb5
    %46 = llvm.icmp "slt" %44, %19 : i64
    llvm.cond_br %46, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    %47 = llvm.getelementptr %27[%29] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %48 = llvm.mul %42, %19 : i64
    %49 = llvm.add %48, %44 : i64
    %50 = llvm.getelementptr %47[%49] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %51 = llvm.load %50 {alignment = 4 : i64} : !llvm.ptr -> vector<4xf32>
    %52 = llvm.extractelement %51[%5 : i64] : vector<4xf32>
    %53 = llvm.insertelement %52, %1[%5 : i64] : vector<1xf32>
    %54 = llvm.extractelement %51[%4 : i64] : vector<4xf32>
    %55 = llvm.insertelement %54, %1[%5 : i64] : vector<1xf32>
    %56 = llvm.extractelement %51[%3 : i64] : vector<4xf32>
    %57 = llvm.insertelement %56, %1[%5 : i64] : vector<1xf32>
    %58 = llvm.extractelement %51[%2 : i64] : vector<4xf32>
    %59 = llvm.insertelement %58, %1[%5 : i64] : vector<1xf32>
    %60 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %61 = llvm.add %60, %44 overflow<nsw, nuw> : i64
    %62 = llvm.getelementptr inbounds|nuw %23[%61] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %63 = llvm.load %62 : !llvm.ptr -> f32
    %64 = llvm.insertelement %63, %1[%0 : i32] : vector<1xf32>
    %65 = llvm.intr.fmuladd(%53, %64, %45) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %66 = llvm.add %44, %15 : i64
    %67 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %68 = llvm.add %67, %66 overflow<nsw, nuw> : i64
    %69 = llvm.getelementptr inbounds|nuw %23[%68] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %70 = llvm.load %69 : !llvm.ptr -> f32
    %71 = llvm.insertelement %70, %1[%0 : i32] : vector<1xf32>
    %72 = llvm.intr.fmuladd(%55, %71, %65) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %73 = llvm.add %44, %11 : i64
    %74 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %75 = llvm.add %74, %73 overflow<nsw, nuw> : i64
    %76 = llvm.getelementptr inbounds|nuw %23[%75] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %77 = llvm.load %76 : !llvm.ptr -> f32
    %78 = llvm.insertelement %77, %1[%0 : i32] : vector<1xf32>
    %79 = llvm.intr.fmuladd(%57, %78, %72) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %80 = llvm.add %44, %10 : i64
    %81 = llvm.mul %41, %19 overflow<nsw, nuw> : i64
    %82 = llvm.add %81, %80 overflow<nsw, nuw> : i64
    %83 = llvm.getelementptr inbounds|nuw %23[%82] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %84 = llvm.load %83 : !llvm.ptr -> f32
    %85 = llvm.insertelement %84, %1[%0 : i32] : vector<1xf32>
    %86 = llvm.intr.fmuladd(%59, %85, %79) : (vector<1xf32>, vector<1xf32>, vector<1xf32>) -> vector<1xf32>
    %87 = llvm.add %44, %18 : i64
    llvm.br ^bb4(%87, %86 : i64, vector<1xf32>)
  ^bb6:  // pred: ^bb4
    %88 = llvm.getelementptr %20[%42] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %89 = llvm.load %88 {alignment = 4 : i64} : !llvm.ptr -> vector<1xf32>
    %90 = llvm.fadd %45, %89 : vector<1xf32>
    %91 = llvm.fcmp "ugt" %90, %12 : vector<1xf32>
    %92 = llvm.select %91, %90, %12 : vector<1xi1>, vector<1xf32>
    %93 = llvm.extractelement %92[%5 : i64] : vector<1xf32>
    %94 = llvm.add %38, %39 : i64
    %95 = llvm.mul %94, %16 overflow<nsw, nuw> : i64
    %96 = llvm.add %95, %42 overflow<nsw, nuw> : i64
    %97 = llvm.getelementptr inbounds|nuw %34[%96] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %93, %97 : f32, !llvm.ptr
    %98 = llvm.add %42, %15 : i64
    llvm.br ^bb3(%98 : i64)
  ^bb7:  // pred: ^bb3
    %99 = llvm.add %39, %15 : i64
    llvm.br ^bb1(%99 : i64)
  ^bb8:  // pred: ^bb1
    llvm.return %0 : i32
  }
}

