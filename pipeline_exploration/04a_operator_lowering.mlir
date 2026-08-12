=== BEFORE: IR Dump After ConvertTorchUnstructuredToLinalgExtPass (torch dialect, pre-linalg-lowering) ===
// -----// IR Dump After ConvertTorchUnstructuredToLinalgExtPass (torch-iree-torch-unstructured-to-linalg-ext) //----- //
func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>) : !torch.vtensor<[16],f32>
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_16_32_torch.float32> : tensor<16x32xf32>) : !torch.vtensor<[16,32],f32>
  %2 = torch.vtensor.literal(dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>) : !torch.vtensor<[32],f32>
  %__auto.constant_32_64_torch.float32 = util.global.load @__auto.constant_32_64_torch.float32 : tensor<32x64xf32>
  %3 = torch_c.from_builtin_tensor %__auto.constant_32_64_torch.float32 : tensor<32x64xf32> -> !torch.vtensor<[32,64],f32>
  %4 = torch.aten.transpose.int %3, %int0, %int1 : !torch.vtensor<[32,64],f32>, !torch.int, !torch.int -> !torch.vtensor<[64,32],f32>
  %5 = torch.aten.mm %arg0, %4 : !torch.vtensor<[32,64],f32>, !torch.vtensor<[64,32],f32> -> !torch.vtensor<[32,32],f32>
  %6 = torch.aten.add.Tensor %5, %2, %int1 : !torch.vtensor<[32,32],f32>, !torch.vtensor<[32],f32>, !torch.int -> !torch.vtensor<[32,32],f32>
  %7 = torch.aten.relu %6 : !torch.vtensor<[32,32],f32> -> !torch.vtensor<[32,32],f32>
  %8 = torch.aten.transpose.int %1, %int0, %int1 : !torch.vtensor<[16,32],f32>, !torch.int, !torch.int -> !torch.vtensor<[32,16],f32>
  %9 = torch.aten.mm %7, %8 : !torch.vtensor<[32,32],f32>, !torch.vtensor<[32,16],f32> -> !torch.vtensor<[32,16],f32>
  %10 = torch.aten.add.Tensor %9, %0, %int1 : !torch.vtensor<[32,16],f32>, !torch.vtensor<[16],f32>, !torch.int -> !torch.vtensor<[32,16],f32>
  return %10 : !torch.vtensor<[32,16],f32>
}

// -----// IR Dump Before ConvertTorchToLinalg (convert-torch-to-linalg) //----- //
func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>) : !torch.vtensor<[16],f32>
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_16_32_torch.float32> : tensor<16x32xf32>) : !torch.vtensor<[16,32],f32>
  %2 = torch.vtensor.literal(dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>) : !torch.vtensor<[32],f32>
  %__auto.constant_32_64_torch.float32 = util.global.load @__auto.constant_32_64_torch.float32 : tensor<32x64xf32>
  %3 = torch_c.from_builtin_tensor %__auto.constant_32_64_torch.float32 : tensor<32x64xf32> -> !torch.vtensor<[32,64],f32>
  %4 = torch.aten.transpose.int %3, %int0, %int1 : !torch.vtensor<[32,64],f32>, !torch.int, !torch.int -> !torch.vtensor<[64,32],f32>
  %5 = torch.aten.mm %arg0, %4 : !torch.vtensor<[32,64],f32>, !torch.vtensor<[64,32],f32> -> !torch.vtensor<[32,32],f32>
  %6 = torch.aten.add.Tensor %5, %2, %int1 : !torch.vtensor<[32,32],f32>, !torch.vtensor<[32],f32>, !torch.int -> !torch.vtensor<[32,32],f32>
  %7 = torch.aten.relu %6 : !torch.vtensor<[32,32],f32> -> !torch.vtensor<[32,32],f32>
  %8 = torch.aten.transpose.int %1, %int0, %int1 : !torch.vtensor<[16,32],f32>, !torch.int, !torch.int -> !torch.vtensor<[32,16],f32>
  %9 = torch.aten.mm %7, %8 : !torch.vtensor<[32,32],f32>, !torch.vtensor<[32,16],f32> -> !torch.vtensor<[32,16],f32>
  %10 = torch.aten.add.Tensor %9, %0, %int1 : !torch.vtensor<[32,16],f32>, !torch.vtensor<[16],f32>, !torch.int -> !torch.vtensor<[32,16],f32>
  return %10 : !torch.vtensor<[32,16],f32>
}


=== AFTER: IR Dump After ConvertTorchToLinalg (convert-torch-to-linalg) ===
// -----// IR Dump After ConvertTorchToLinalg (convert-torch-to-linalg) //----- //
func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %0 = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[32,64],f32> -> tensor<32x64xf32>
  %int1 = torch.constant.int 1
  %c1_i64 = arith.constant 1 : i64
  %int0 = torch.constant.int 0
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>) : !torch.vtensor<[16],f32>
  %2 = torch_c.to_builtin_tensor %1 : !torch.vtensor<[16],f32> -> tensor<16xf32>
  %3 = torch.vtensor.literal(dense_resource<torch_tensor_16_32_torch.float32> : tensor<16x32xf32>) : !torch.vtensor<[16,32],f32>
  %4 = torch_c.to_builtin_tensor %3 : !torch.vtensor<[16,32],f32> -> tensor<16x32xf32>
  %5 = torch.vtensor.literal(dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>) : !torch.vtensor<[32],f32>
  %6 = torch_c.to_builtin_tensor %5 : !torch.vtensor<[32],f32> -> tensor<32xf32>
  %__auto.constant_32_64_torch.float32 = util.global.load @__auto.constant_32_64_torch.float32 : tensor<32x64xf32>
  %7 = torch_c.from_builtin_tensor %__auto.constant_32_64_torch.float32 : tensor<32x64xf32> -> !torch.vtensor<[32,64],f32>
  %8 = torch_c.to_builtin_tensor %7 : !torch.vtensor<[32,64],f32> -> tensor<32x64xf32>
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %9 = tensor.empty() : tensor<64x32xf32>
  %transposed = linalg.transpose ins(%8 : tensor<32x64xf32>) outs(%9 : tensor<64x32xf32>) permutation = [1, 0] 
  %cast = tensor.cast %transposed : tensor<64x32xf32> to tensor<64x32xf32>
  %c0_0 = arith.constant 0 : index
  %dim = tensor.dim %0, %c0_0 : tensor<32x64xf32>
  %c1_1 = arith.constant 1 : index
  %dim_2 = tensor.dim %cast, %c1_1 : tensor<64x32xf32>
  %10 = tensor.empty(%dim, %dim_2) : tensor<?x?xf32>
  %cst = arith.constant 0.000000e+00 : f32
  %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %12 = linalg.matmul ins(%0, %cast : tensor<32x64xf32>, tensor<64x32xf32>) outs(%11 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %cast_3 = tensor.cast %12 : tensor<?x?xf32> to tensor<32x32xf32>
  %c1_4 = arith.constant 1 : index
  %c0_5 = arith.constant 0 : index
  %c32_6 = arith.constant 32 : index
  %c1_7 = arith.constant 1 : index
  %c32_8 = arith.constant 32 : index
  %c0_9 = arith.constant 0 : index
  %c32_10 = arith.constant 32 : index
  %13 = tensor.empty() : tensor<32x32xf32>
  %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%cast_3, %6 : tensor<32x32xf32>, tensor<32xf32>) outs(%13 : tensor<32x32xf32>) {
  ^bb0(%in: f32, %in_37: f32, %out: f32):
    %24 = arith.sitofp %c1_i64 : i64 to f32
    %25 = arith.mulf %in_37, %24 : f32
    %26 = arith.addf %in, %25 : f32
    linalg.yield %26 : f32
  } -> tensor<32x32xf32>
  %cast_11 = tensor.cast %14 : tensor<32x32xf32> to tensor<32x32xf32>
  %c1_12 = arith.constant 1 : index
  %c0_13 = arith.constant 0 : index
  %c32_14 = arith.constant 32 : index
  %c1_15 = arith.constant 1 : index
  %c32_16 = arith.constant 32 : index
  %15 = tensor.empty() : tensor<32x32xf32>
  %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%cast_11 : tensor<32x32xf32>) outs(%15 : tensor<32x32xf32>) {
  ^bb0(%in: f32, %out: f32):
    %cst_37 = arith.constant 0.000000e+00 : f32
    %24 = arith.cmpf ugt, %in, %cst_37 : f32
    %25 = arith.select %24, %in, %cst_37 : f32
    linalg.yield %25 : f32
  } -> tensor<32x32xf32>
  %cast_17 = tensor.cast %16 : tensor<32x32xf32> to tensor<32x32xf32>
  %c0_18 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c1_19 = arith.constant 1 : index
  %c32_20 = arith.constant 32 : index
  %17 = tensor.empty() : tensor<32x16xf32>
  %transposed_21 = linalg.transpose ins(%4 : tensor<16x32xf32>) outs(%17 : tensor<32x16xf32>) permutation = [1, 0] 
  %cast_22 = tensor.cast %transposed_21 : tensor<32x16xf32> to tensor<32x16xf32>
  %c0_23 = arith.constant 0 : index
  %dim_24 = tensor.dim %cast_17, %c0_23 : tensor<32x32xf32>
  %c1_25 = arith.constant 1 : index
  %dim_26 = tensor.dim %cast_22, %c1_25 : tensor<32x16xf32>
  %18 = tensor.empty(%dim_24, %dim_26) : tensor<?x?xf32>
  %cst_27 = arith.constant 0.000000e+00 : f32
  %19 = linalg.fill ins(%cst_27 : f32) outs(%18 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %20 = linalg.matmul ins(%cast_17, %cast_22 : tensor<32x32xf32>, tensor<32x16xf32>) outs(%19 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %cast_28 = tensor.cast %20 : tensor<?x?xf32> to tensor<32x16xf32>
  %c1_29 = arith.constant 1 : index
  %c0_30 = arith.constant 0 : index
  %c32_31 = arith.constant 32 : index
  %c1_32 = arith.constant 1 : index
  %c16_33 = arith.constant 16 : index
  %c0_34 = arith.constant 0 : index
  %c16_35 = arith.constant 16 : index
  %21 = tensor.empty() : tensor<32x16xf32>
  %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%cast_28, %2 : tensor<32x16xf32>, tensor<16xf32>) outs(%21 : tensor<32x16xf32>) {
  ^bb0(%in: f32, %in_37: f32, %out: f32):
    %24 = arith.sitofp %c1_i64 : i64 to f32
    %25 = arith.mulf %in_37, %24 : f32
    %26 = arith.addf %in, %25 : f32
    linalg.yield %26 : f32
  } -> tensor<32x16xf32>
  %cast_36 = tensor.cast %22 : tensor<32x16xf32> to tensor<32x16xf32>
  %23 = torch_c.from_builtin_tensor %cast_36 : tensor<32x16xf32> -> !torch.vtensor<[32,16],f32>
  return %23 : !torch.vtensor<[32,16],f32>
}

// -----// IR Dump Before CSEPass (cse) //----- //
func.func @main(%arg0: !torch.vtensor<[32,64],f32>) -> !torch.vtensor<[32,16],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %0 = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[32,64],f32> -> tensor<32x64xf32>
  %int1 = torch.constant.int 1
  %c1_i64 = arith.constant 1 : i64
  %int0 = torch.constant.int 0
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>) : !torch.vtensor<[16],f32>
  %2 = torch_c.to_builtin_tensor %1 : !torch.vtensor<[16],f32> -> tensor<16xf32>
  %3 = torch.vtensor.literal(dense_resource<torch_tensor_16_32_torch.float32> : tensor<16x32xf32>) : !torch.vtensor<[16,32],f32>
  %4 = torch_c.to_builtin_tensor %3 : !torch.vtensor<[16,32],f32> -> tensor<16x32xf32>
  %5 = torch.vtensor.literal(dense_resource<torch_tensor_32_torch.float32> : tensor<32xf32>) : !torch.vtensor<[32],f32>
  %6 = torch_c.to_builtin_tensor %5 : !torch.vtensor<[32],f32> -> tensor<32xf32>
  %__auto.constant_32_64_torch.float32 = util.global.load @__auto.constant_32_64_torch.float32 : tensor<32x64xf32>
  %7 = torch_c.from_builtin_tensor %__auto.constant_32_64_torch.float32 : tensor<32x64xf32> -> !torch.vtensor<[32,64],f32>
  %8 = torch_c.to_builtin_tensor %7 : !torch.vtensor<[32,64],f32> -> tensor<32x64xf32>
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %9 = tensor.empty() : tensor<64x32xf32>
  %transposed = linalg.transpose ins(%8 : tensor<32x64xf32>) outs(%9 : tensor<64x32xf32>) permutation = [1, 0] 
  %cast = tensor.cast %transposed : tensor<64x32xf32> to tensor<64x32xf32>
  %c0_0 = arith.constant 0 : index
  %dim = tensor.dim %0, %c0_0 : tensor<32x64xf32>
  %c1_1 = arith.constant 1 : index
  %dim_2 = tensor.dim %cast, %c1_1 : tensor<64x32xf32>
  %10 = tensor.empty(%dim, %dim_2) : tensor<?x?xf32>
  %cst = arith.constant 0.000000e+00 : f32
  %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %12 = linalg.matmul ins(%0, %cast : tensor<32x64xf32>, tensor<64x32xf32>) outs(%11 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %cast_3 = tensor.cast %12 : tensor<?x?xf32> to tensor<32x32xf32>
  %c1_4 = arith.constant 1 : index
  %c0_5 = arith.constant 0 : index
  %c32_6 = arith.constant 32 : index
  %c1_7 = arith.constant 1 : index
  %c32_8 = arith.constant 32 : index
  %c0_9 = arith.constant 0 : index
  %c32_10 = arith.constant 32 : index
  %13 = tensor.empty() : tensor<32x32xf32>
  %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%cast_3, %6 : tensor<32x32xf32>, tensor<32xf32>) outs(%13 : tensor<32x32xf32>) {
  ^bb0(%in: f32, %in_37: f32, %out: f32):
    %24 = arith.sitofp %c1_i64 : i64 to f32
    %25 = arith.mulf %in_37, %24 : f32
    %26 = arith.addf %in, %25 : f32
    linalg.yield %26 : f32
  } -> tensor<32x32xf32>
  %cast_11 = tensor.cast %14 : tensor<32x32xf32> to tensor<32x32xf32>
  %c1_12 = arith.constant 1 : index
  %c0_13 = arith.constant 0 : index
  %c32_14 = arith.constant 32 : index
  %c1_15 = arith.constant 1 : index
  %c32_16 = arith.constant 32 : index
  %15 = tensor.empty() : tensor<32x32xf32>
  %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%cast_11 : tensor<32x32xf32>) outs(%15 : tensor<32x32xf32>) {
  ^bb0(%in: f32, %out: f32):
    %cst_37 = arith.constant 0.000000e+00 : f32
    %24 = arith.cmpf ugt, %in, %cst_37 : f32
    %25 = arith.select %24, %in, %cst_37 : f32
    linalg.yield %25 : f32
  } -> tensor<32x32xf32>
  %cast_17 = tensor.cast %16 : tensor<32x32xf32> to tensor<32x32xf32>
  %c0_18 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c1_19 = arith.constant 1 : index
  %c32_20 = arith.constant 32 : index
  %17 = tensor.empty() : tensor<32x16xf32>
  %transposed_21 = linalg.transpose ins(%4 : tensor<16x32xf32>) outs(%17 : tensor<32x16xf32>) permutation = [1, 0] 
  %cast_22 = tensor.cast %transposed_21 : tensor<32x16xf32> to tensor<32x16xf32>
  %c0_23 = arith.constant 0 : index
  %dim_24 = tensor.dim %cast_17, %c0_23 : tensor<32x32xf32>
  %c1_25 = arith.constant 1 : index
  %dim_26 = tensor.dim %cast_22, %c1_25 : tensor<32x16xf32>
  %18 = tensor.empty(%dim_24, %dim_26) : tensor<?x?xf32>
  %cst_27 = arith.constant 0.000000e+00 : f32
  %19 = linalg.fill ins(%cst_27 : f32) outs(%18 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %20 = linalg.matmul ins(%cast_17, %cast_22 : tensor<32x32xf32>, tensor<32x16xf32>) outs(%19 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %cast_28 = tensor.cast %20 : tensor<?x?xf32> to tensor<32x16xf32>
  %c1_29 = arith.constant 1 : index
  %c0_30 = arith.constant 0 : index
  %c32_31 = arith.constant 32 : index
  %c1_32 = arith.constant 1 : index
  %c16_33 = arith.constant 16 : index
  %c0_34 = arith.constant 0 : index
  %c16_35 = arith.constant 16 : index
  %21 = tensor.empty() : tensor<32x16xf32>
  %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%cast_28, %2 : tensor<32x16xf32>, tensor<16xf32>) outs(%21 : tensor<32x16xf32>) {
  ^bb0(%in: f32, %in_37: f32, %out: f32):
    %24 = arith.sitofp %c1_i64 : i64 to f32
    %25 = arith.mulf %in_37, %24 : f32
    %26 = arith.addf %in, %25 : f32
    linalg.yield %26 : f32
  } -> tensor<32x16xf32>
  %cast_36 = tensor.cast %22 : tensor<32x16xf32> to tensor<32x16xf32>
  %23 = torch_c.from_builtin_tensor %cast_36 : tensor<32x16xf32> -> !torch.vtensor<[32,16],f32>
  return %23 : !torch.vtensor<[32,16],f32>
}

