=== IR Dump After TileAndDistributeToWorkgroupsUsingForallOpPass (workgroup-level tiling, first occurrence) ===
// -----// IR Dump After TileAndDistributeToWorkgroupsUsingForallOpPass (iree-codegen-tile-and-distribute-to-workgroups-using-forall-op) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>
  %c0 = arith.constant 0 : index
  %c2048 = arith.constant 2048 : index
  %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32xf32>>
  %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
  %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
  %5 = tensor.empty() : tensor<32x32xf32>
  %6 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg1 = %5) -> (tensor<32x32xf32>) {
    %extracted_slice = tensor.extract_slice %3[%arg0, 0] [8, 64] [1, 1] : tensor<32x64xf32> to tensor<8x64xf32>
    %7 = tensor.empty() : tensor<8x32xf32>
    %8 = linalg.fill {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} ins(%cst : f32) outs(%7 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %9 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32, 0], distribution = [8, 32, 0], vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 4]>} ins(%extracted_slice, %4 : tensor<8x64xf32>, tensor<32x64xf32>) outs(%8 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %extracted_slice_1 = tensor.extract_slice %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<32x32xf32> to tensor<8x32xf32>
    %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%9, %cst_0 : tensor<8x32xf32>, tensor<32xf32>) outs(%extracted_slice_1 : tensor<8x32xf32>) attrs =  {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %11 = arith.addf %in, %in_2 : f32
      %12 = arith.cmpf ugt, %11, %cst : f32
      %13 = arith.select %12, %11, %cst : f32
      linalg.yield %13 : f32
    } -> tensor<8x32xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %10 into %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<8x32xf32> into tensor<32x32xf32>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [32, 32], strides = [1, 1] : tensor<32x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32xf32>>
  return
}

// -----// IR Dump Before BufferizeDispatchTensorLoadStorePass (iree-codegen-bufferize-dispatch-tensor-load-store) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>
  %c0 = arith.constant 0 : index
  %c2048 = arith.constant 2048 : index
  %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32xf32>>
  %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
  %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
  %5 = tensor.empty() : tensor<32x32xf32>
  %6 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg1 = %5) -> (tensor<32x32xf32>) {
    %extracted_slice = tensor.extract_slice %3[%arg0, 0] [8, 64] [1, 1] : tensor<32x64xf32> to tensor<8x64xf32>
    %7 = tensor.empty() : tensor<8x32xf32>
    %8 = linalg.fill {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} ins(%cst : f32) outs(%7 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %9 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32, 0], distribution = [8, 32, 0], vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 4]>} ins(%extracted_slice, %4 : tensor<8x64xf32>, tensor<32x64xf32>) outs(%8 : tensor<8x32xf32>) -> tensor<8x32xf32>
    %extracted_slice_1 = tensor.extract_slice %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<32x32xf32> to tensor<8x32xf32>
    %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%9, %cst_0 : tensor<8x32xf32>, tensor<32xf32>) outs(%extracted_slice_1 : tensor<8x32xf32>) attrs =  {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %11 = arith.addf %in, %in_2 : f32
      %12 = arith.cmpf ugt, %11, %cst : f32
      %13 = arith.select %12, %11, %cst : f32
      linalg.yield %13 : f32
    } -> tensor<8x32xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %10 into %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<8x32xf32> into tensor<32x32xf32>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [32, 32], strides = [1, 1] : tensor<32x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32xf32>>
  return
}

// -----// IR Dump Before TileAndDistributeToWorkgroupsUsingForallOpPass (iree-codegen-tile-and-distribute-to-workgroups-using-forall-op) //----- //
func.func @main$async_dispatch_1_matmul_32x16x32_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32xf32>>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>
  %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32xf32>> -> tensor<32x32xf32>
  %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>> -> tensor<16x32xf32>
  %5 = tensor.empty() : tensor<32x16xf32>
  %6 = linalg.fill {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 16], vector_common_parallel = [1, 1]>} ins(%cst : f32) outs(%5 : tensor<32x16xf32>) -> tensor<32x16xf32>
  %7 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 16, 0], distribution = [8, 16, 0], vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 4]>} ins(%3, %4 : tensor<32x32xf32>, tensor<16x32xf32>) outs(%6 : tensor<32x16xf32>) -> tensor<32x16xf32>
  %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %cst_0 : tensor<32x16xf32>, tensor<16xf32>) outs(%5 : tensor<32x16xf32>) attrs =  {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 16], vector_common_parallel = [1, 1]>} {
  ^bb0(%in: f32, %in_1: f32, %out: f32):
    %9 = arith.addf %in, %in_1 : f32
    linalg.yield %9 : f32
  } -> tensor<32x16xf32>
  iree_tensor_ext.dispatch.tensor.store %8, %2, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : tensor<32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>
  return
}


=== IR Dump After LLVMCPUTilePass (iree-llvmcpu-tile) — vector/tile-size level tiling inside the dispatch, first occurrence ===
// -----// IR Dump After LLVMCPUTilePass (iree-llvmcpu-tile) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>
  %c0 = arith.constant 0 : index
  %c2048 = arith.constant 2048 : index
  %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  %3 = iree_codegen.load_from_buffer %0 : memref<32x64xf32, #hal.descriptor_type<storage_buffer>> -> tensor<32x64xf32>
  %4 = iree_codegen.load_from_buffer %1 : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> -> tensor<32x64xf32>
  %5 = tensor.empty() : tensor<32x32xf32>
  %6 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg1 = %5) -> (tensor<32x32xf32>) {
    %extracted_slice = tensor.extract_slice %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<32x32xf32> to tensor<8x32xf32>
    %7 = scf.forall (%arg2, %arg3) in (8, 32) shared_outs(%arg4 = %extracted_slice) -> (tensor<8x32xf32>) {
      %8 = tensor.empty() : tensor<1x1xf32>
      %9 = linalg.fill {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} ins(%cst : f32) outs(%8 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %10 = scf.for %arg5 = %c0 to %c64 step %c4 iter_args(%arg6 = %9) -> (tensor<1x1xf32>) {
        %12 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg2, %arg0]
        %extracted_slice_3 = tensor.extract_slice %3[%12, %arg5] [1, 4] [1, 1] : tensor<32x64xf32> to tensor<1x4xf32>
        %extracted_slice_4 = tensor.extract_slice %4[%arg3, %arg5] [1, 4] [1, 1] : tensor<32x64xf32> to tensor<1x4xf32>
        %13 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32, 0], distribution = [8, 32, 0], vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 4]>} ins(%extracted_slice_3, %extracted_slice_4 : tensor<1x4xf32>, tensor<1x4xf32>) outs(%arg6 : tensor<1x1xf32>) -> tensor<1x1xf32>
        scf.yield %13 : tensor<1x1xf32>
      }
      %extracted_slice_1 = tensor.extract_slice %cst_0[%arg3] [1] [1] : tensor<32xf32> to tensor<1xf32>
      %extracted_slice_2 = tensor.extract_slice %arg4[%arg2, %arg3] [1, 1] [1, 1] : tensor<8x32xf32> to tensor<1x1xf32>
      %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_1 : tensor<1x1xf32>, tensor<1xf32>) outs(%extracted_slice_2 : tensor<1x1xf32>) attrs =  {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %12 = arith.addf %in, %in_3 : f32
        %13 = arith.cmpf ugt, %12, %cst : f32
        %14 = arith.select %13, %12, %cst : f32
        linalg.yield %14 : f32
      } -> tensor<1x1xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %11 into %arg4[%arg2, %arg3] [1, 1] [1, 1] : tensor<1x1xf32> into tensor<8x32xf32>
      }
    }
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %7 into %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<8x32xf32> into tensor<32x32xf32>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  iree_codegen.store_to_buffer %6, %2 : tensor<32x32xf32> into memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  return
}

// -----// IR Dump Before FuseTensorPadWithConsumerPass (iree-codegen-fuse-tensor-pad-with-consumer) //----- //
func.func @main$async_dispatch_0_matmul_32x32x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = CPUDoubleTilingExpert, {enable_loop_peeling}>} {
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>
  %c0 = arith.constant 0 : index
  %c2048 = arith.constant 2048 : index
  %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<32x64xf32, #hal.descriptor_type<storage_buffer>>
  %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2048) flags(ReadOnly) : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
  %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  %3 = iree_codegen.load_from_buffer %0 : memref<32x64xf32, #hal.descriptor_type<storage_buffer>> -> tensor<32x64xf32>
  %4 = iree_codegen.load_from_buffer %1 : memref<32x64xf32, strided<[64, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> -> tensor<32x64xf32>
  %5 = tensor.empty() : tensor<32x32xf32>
  %6 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg1 = %5) -> (tensor<32x32xf32>) {
    %extracted_slice = tensor.extract_slice %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<32x32xf32> to tensor<8x32xf32>
    %7 = scf.forall (%arg2, %arg3) in (8, 32) shared_outs(%arg4 = %extracted_slice) -> (tensor<8x32xf32>) {
      %8 = tensor.empty() : tensor<1x1xf32>
      %9 = linalg.fill {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} ins(%cst : f32) outs(%8 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %10 = scf.for %arg5 = %c0 to %c64 step %c4 iter_args(%arg6 = %9) -> (tensor<1x1xf32>) {
        %12 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg2, %arg0]
        %extracted_slice_3 = tensor.extract_slice %3[%12, %arg5] [1, 4] [1, 1] : tensor<32x64xf32> to tensor<1x4xf32>
        %extracted_slice_4 = tensor.extract_slice %4[%arg3, %arg5] [1, 4] [1, 1] : tensor<32x64xf32> to tensor<1x4xf32>
        %13 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32, 0], distribution = [8, 32, 0], vector_common_parallel = [1, 1, 0], vector_reduction = [0, 0, 4]>} ins(%extracted_slice_3, %extracted_slice_4 : tensor<1x4xf32>, tensor<1x4xf32>) outs(%arg6 : tensor<1x1xf32>) -> tensor<1x1xf32>
        scf.yield %13 : tensor<1x1xf32>
      }
      %extracted_slice_1 = tensor.extract_slice %cst_0[%arg3] [1] [1] : tensor<32xf32> to tensor<1xf32>
      %extracted_slice_2 = tensor.extract_slice %arg4[%arg2, %arg3] [1, 1] [1, 1] : tensor<8x32xf32> to tensor<1x1xf32>
      %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_1 : tensor<1x1xf32>, tensor<1xf32>) outs(%extracted_slice_2 : tensor<1x1xf32>) attrs =  {lowering_config = #iree_cpu.lowering_config<cache_parallel = [8, 32], vector_common_parallel = [1, 1]>} {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %12 = arith.addf %in, %in_3 : f32
        %13 = arith.cmpf ugt, %12, %cst : f32
        %14 = arith.select %13, %12, %cst : f32
        linalg.yield %14 : f32
      } -> tensor<1x1xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %11 into %arg4[%arg2, %arg3] [1, 1] [1, 1] : tensor<1x1xf32> into tensor<8x32xf32>
      }
    }
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %7 into %arg1[%arg0, 0] [8, 32] [1, 1] : tensor<8x32xf32> into tensor<32x32xf32>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  iree_codegen.store_to_buffer %6, %2 : tensor<32x32xf32> into memref<32x32xf32, #hal.descriptor_type<storage_buffer>>
  return
}

