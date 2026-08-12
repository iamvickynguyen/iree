=== BEFORE: IR Dump After EliminateEmptyTensorsPass (tensor SSA form, note tensor<8x16xf32> etc) ===
// -----// IR Dump After EliminateEmptyTensorsPass (iree-eliminate-empty-tensors) //----- //
func.func @main$async_dispatch_1_matmul_32x16x32_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %cst = arith.constant dense<0.000000e+00> : vector<1x1xf32>
  %0 = ub.poison : f32
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c32 = arith.constant 32 : index
  %cst_0 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
  %c0 = arith.constant 0 : index
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x16xf32, #hal.descriptor_type<storage_buffer>>
  %4 = iree_codegen.load_from_buffer %1 : memref<32x32xf32, #hal.descriptor_type<storage_buffer>> -> tensor<32x32xf32>
  %5 = iree_codegen.load_from_buffer %2 : memref<16x32xf32, #hal.descriptor_type<storage_buffer>> -> tensor<16x32xf32>
  %6 = iree_codegen.load_from_buffer %3 : memref<32x16xf32, #hal.descriptor_type<storage_buffer>> -> tensor<32x16xf32>
  %7 = tensor.empty() : tensor<32x16xf32>
  %8 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg1 = %6) -> (tensor<32x16xf32>) {
    %extracted_slice = tensor.extract_slice %arg1[%arg0, 0] [8, 16] [1, 1] : tensor<32x16xf32> to tensor<8x16xf32>
    %9 = scf.for %arg2 = %c0 to %c8 step %c1 iter_args(%arg3 = %extracted_slice) -> (tensor<8x16xf32>) {
      %10 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg2, %arg0]
      %11 = scf.for %arg4 = %c0 to %c16 step %c1 iter_args(%arg5 = %arg3) -> (tensor<8x16xf32>) {
        %12 = scf.for %arg6 = %c0 to %c32 step %c4 iter_args(%arg7 = %cst) -> (vector<1x1xf32>) {
          %17 = vector.transfer_read %4[%10, %arg6], %0 {in_bounds = [true, true]} : tensor<32x32xf32>, vector<1x4xf32>
          %18 = vector.transfer_read %5[%arg4, %arg6], %0 {in_bounds = [true, true]} : tensor<16x32xf32>, vector<1x4xf32>
          %19 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %17, %18, %arg7 : vector<1x4xf32>, vector<1x4xf32> into vector<1x1xf32>
          scf.yield %19 : vector<1x1xf32>
        }
        %13 = vector.transfer_read %cst_0[%arg4], %0 {in_bounds = [true]} : tensor<16xf32>, vector<1xf32>
        %14 = vector.shape_cast %13 : vector<1xf32> to vector<1x1xf32>
        %15 = arith.addf %12, %14 : vector<1x1xf32>
        %16 = vector.transfer_write %15, %arg5[%arg2, %arg4] {in_bounds = [true, true]} : vector<1x1xf32>, tensor<8x16xf32>
        scf.yield %16 : tensor<8x16xf32>
      }
      scf.yield %11 : tensor<8x16xf32>
    }
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %9 into %arg1[%arg0, 0] [8, 16] [1, 1] : tensor<8x16xf32> into tensor<32x16xf32>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  iree_codegen.store_to_buffer %8, %3 : tensor<32x16xf32> into memref<32x16xf32, #hal.descriptor_type<storage_buffer>>
  return
}

// -----// IR Dump Before EmptyTensorToAllocTensorPass (empty-tensor-to-alloc-tensor) //----- //
func.func @main$async_dispatch_1_matmul_32x16x32_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %cst = arith.constant dense<0.000000e+00> : vector<1x1xf32>
  %0 = ub.poison : f32
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c32 = arith.constant 32 : index
  %cst_0 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
  %c0 = arith.constant 0 : index
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<16x32xf32, #hal.descriptor_type<storage_buffer>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x16xf32, #hal.descriptor_type<storage_buffer>>
  %4 = iree_codegen.load_from_buffer %1 : memref<32x32xf32, #hal.descriptor_type<storage_buffer>> -> tensor<32x32xf32>
  %5 = iree_codegen.load_from_buffer %2 : memref<16x32xf32, #hal.descriptor_type<storage_buffer>> -> tensor<16x32xf32>
  %6 = iree_codegen.load_from_buffer %3 : memref<32x16xf32, #hal.descriptor_type<storage_buffer>> -> tensor<32x16xf32>
  %7 = tensor.empty() : tensor<32x16xf32>
  %8 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg1 = %6) -> (tensor<32x16xf32>) {
    %extracted_slice = tensor.extract_slice %arg1[%arg0, 0] [8, 16] [1, 1] : tensor<32x16xf32> to tensor<8x16xf32>
    %9 = scf.for %arg2 = %c0 to %c8 step %c1 iter_args(%arg3 = %extracted_slice) -> (tensor<8x16xf32>) {
      %10 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg2, %arg0]
      %11 = scf.for %arg4 = %c0 to %c16 step %c1 iter_args(%arg5 = %arg3) -> (tensor<8x16xf32>) {
        %12 = scf.for %arg6 = %c0 to %c32 step %c4 iter_args(%arg7 = %cst) -> (vector<1x1xf32>) {
          %17 = vector.transfer_read %4[%10, %arg6], %0 {in_bounds = [true, true]} : tensor<32x32xf32>, vector<1x4xf32>
          %18 = vector.transfer_read %5[%arg4, %arg6], %0 {in_bounds = [true, true]} : tensor<16x32xf32>, vector<1x4xf32>
          %19 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %17, %18, %arg7 : vector<1x4xf32>, vector<1x4xf32> into vector<1x1xf32>
          scf.yield %19 : vector<1x1xf32>
        }
        %13 = vector.transfer_read %cst_0[%arg4], %0 {in_bounds = [true]} : tensor<16xf32>, vector<1xf32>
        %14 = vector.shape_cast %13 : vector<1xf32> to vector<1x1xf32>
        %15 = arith.addf %12, %14 : vector<1x1xf32>
        %16 = vector.transfer_write %15, %arg5[%arg2, %arg4] {in_bounds = [true, true]} : vector<1x1xf32>, tensor<8x16xf32>
        scf.yield %16 : tensor<8x16xf32>
      }
      scf.yield %11 : tensor<8x16xf32>
    }
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %9 into %arg1[%arg0, 0] [8, 16] [1, 1] : tensor<8x16xf32> into tensor<32x16xf32>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  iree_codegen.store_to_buffer %8, %3 : tensor<32x16xf32> into memref<32x16xf32, #hal.descriptor_type<storage_buffer>>
  return
}


=== AFTER: IR Dump After IREEComprehensiveBufferizePass (memref form) ===
// -----// IR Dump After IREEComprehensiveBufferizePass (iree-codegen-iree-comprehensive-bufferize) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %c2048 = arith.constant 2048 : index
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1x1xf32>
  %0 = ub.poison : f32
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %cst_0 = arith.constant dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>
  %1 = bufferization.to_buffer %cst_0 read_only : tensor<32xf32> to memref<32xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32, #hal.descriptor_type<storage_buffer>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  scf.forall (%arg0) = (0) to (32) step (8) {
    %subview = memref.subview %4[%arg0, 0] [8, 32] [1, 1] : memref<32x32xf32, #hal.descriptor_type<storage_buffer>> to memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    %5 = scf.for %arg1 = %c0 to %c8 step %c1 iter_args(%arg2 = %subview) -> (memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
      %6 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg1, %arg0]
      %7 = scf.for %arg3 = %c0 to %c32 step %c1 iter_args(%arg4 = %arg2) -> (memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
        %8 = scf.for %arg5 = %c0 to %c64 step %c4 iter_args(%arg6 = %cst) -> (vector<1x1xf32>) {
          %14 = vector.transfer_read %2[%6, %arg5], %0 {in_bounds = [true, true]} : memref<32x64xf32, #hal.descriptor_type<storage_buffer>>, vector<1x4xf32>
          %15 = vector.transfer_read %3[%arg3, %arg5], %0 {in_bounds = [true, true]} : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, vector<1x4xf32>
          %16 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %14, %15, %arg6 : vector<1x4xf32>, vector<1x4xf32> into vector<1x1xf32>
          scf.yield %16 : vector<1x1xf32>
        }
        %9 = vector.transfer_read %1[%arg3], %0 {in_bounds = [true]} : memref<32xf32>, vector<1xf32>
        %10 = vector.shape_cast %9 : vector<1xf32> to vector<1x1xf32>
        %11 = arith.addf %8, %10 : vector<1x1xf32>
        %12 = arith.cmpf ugt, %11, %cst : vector<1x1xf32>
        %13 = arith.select %12, %11, %cst : vector<1x1xi1>, vector<1x1xf32>
        vector.transfer_write %13, %arg4[%arg1, %arg3] {in_bounds = [true, true]} : vector<1x1xf32>, memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
        scf.yield %arg4 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
      }
      scf.yield %7 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    }
    %subview_1 = memref.subview %4[%arg0, 0] [8, 32] [1, 1] : memref<32x32xf32, #hal.descriptor_type<storage_buffer>> to memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%subview_1 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4 : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>) outs(%4 : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  return
}

// -----// IR Dump Before IREEInjectAssumeAlignmentPass (iree-codegen-inject-assume-alignment) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %c2048 = arith.constant 2048 : index
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<1x1xf32>
  %0 = ub.poison : f32
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %cst_0 = arith.constant dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>
  %1 = bufferization.to_buffer %cst_0 read_only : tensor<32xf32> to memref<32xf32>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32, #hal.descriptor_type<storage_buffer>>
  %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  scf.forall (%arg0) = (0) to (32) step (8) {
    %subview = memref.subview %4[%arg0, 0] [8, 32] [1, 1] : memref<32x32xf32, #hal.descriptor_type<storage_buffer>> to memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    %5 = scf.for %arg1 = %c0 to %c8 step %c1 iter_args(%arg2 = %subview) -> (memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
      %6 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg1, %arg0]
      %7 = scf.for %arg3 = %c0 to %c32 step %c1 iter_args(%arg4 = %arg2) -> (memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
        %8 = scf.for %arg5 = %c0 to %c64 step %c4 iter_args(%arg6 = %cst) -> (vector<1x1xf32>) {
          %14 = vector.transfer_read %2[%6, %arg5], %0 {in_bounds = [true, true]} : memref<32x64xf32, #hal.descriptor_type<storage_buffer>>, vector<1x4xf32>
          %15 = vector.transfer_read %3[%arg3, %arg5], %0 {in_bounds = [true, true]} : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>, vector<1x4xf32>
          %16 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %14, %15, %arg6 : vector<1x4xf32>, vector<1x4xf32> into vector<1x1xf32>
          scf.yield %16 : vector<1x1xf32>
        }
        %9 = vector.transfer_read %1[%arg3], %0 {in_bounds = [true]} : memref<32xf32>, vector<1xf32>
        %10 = vector.shape_cast %9 : vector<1xf32> to vector<1x1xf32>
        %11 = arith.addf %8, %10 : vector<1x1xf32>
        %12 = arith.cmpf ugt, %11, %cst : vector<1x1xf32>
        %13 = arith.select %12, %11, %cst : vector<1x1xi1>, vector<1x1xf32>
        vector.transfer_write %13, %arg4[%arg1, %arg3] {in_bounds = [true, true]} : vector<1x1xf32>, memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
        scf.yield %arg4 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
      }
      scf.yield %7 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    }
    %subview_1 = memref.subview %4[%arg0, 0] [8, 32] [1, 1] : memref<32x32xf32, #hal.descriptor_type<storage_buffer>> to memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
    linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) outs(%subview_1 : memref<8x32xf32, strided<[32, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4 : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>) outs(%4 : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  }
  return
}

