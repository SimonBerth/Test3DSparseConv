import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
import numpy as np
import os

# --- Part 1: Your Model Generation Code ---
def create_full_block_model(output_path="fp16_Subm_Mul_Conv_BN_ReLU.onnx"):
    # --- 1. Define Inputs ---
    feats = helper.make_tensor_value_info('Feats', TensorProto.FLOAT16, [1, 16, 128, 1])
    nbhd_map = helper.make_tensor_value_info('NBHDMap', TensorProto.FLOAT16, [1, 128, 64, 64])

    # --- 2. Define Output ---
    # Shape remains (1, 16, 21, 21) as BN and ReLU do not change spatial dimensions
    output = helper.make_tensor_value_info('Output', TensorProto.FLOAT16, [1, 16, 21, 21])

    # --- 3. Define Constants (Initializers) ---

    # A. Reshape & Broadcast Helpers
    new_feats_shape_tensor = helper.make_tensor('target_feats_shape_const', TensorProto.INT64, [4], np.array([16, 128, 1, 1], dtype=np.int64))
    featsinmap_shape_tensor = helper.make_tensor('target_featsinmap_shape_const', TensorProto.INT64, [4], np.array([1, 16, 64, 64], dtype=np.int64))
    
    # B. Conv Weights
    # 1x1 Sum weights (All ones)
    sum_weights = helper.make_tensor('conv_sum_weights', TensorProto.FLOAT16, [1, 128, 1, 1], np.ones((1, 128, 1, 1), dtype=np.float16).flatten())
    # 3x3 Final Conv weights (Random)
    final_conv_weights = helper.make_tensor('final_conv_w', TensorProto.FLOAT16, [16, 16, 3, 3], np.random.uniform(-0.1, 0.1, (16, 16, 3, 3)).astype(np.float16).flatten())

    # C. Batch Normalization Constants (for 16 channels)
    # Scale (Gamma) - initialized to 1.0
    bn_scale = helper.make_tensor('bn_scale', TensorProto.FLOAT16, [16], np.ones(16, dtype=np.float16).flatten())
    # Bias (Beta) - initialized to 0.0
    bn_bias = helper.make_tensor('bn_bias', TensorProto.FLOAT16, [16], np.zeros(16, dtype=np.float16).flatten())
    # Mean - initialized to 0.0
    bn_mean = helper.make_tensor('bn_mean', TensorProto.FLOAT16, [16], np.zeros(16, dtype=np.float16).flatten())
    # Variance - initialized to 1.0
    bn_var = helper.make_tensor('bn_var', TensorProto.FLOAT16, [16], np.ones(16, dtype=np.float16).flatten())

    # --- 4. Define Nodes ---

    # 1. Reshape Feats
    node_reshape_1 = helper.make_node('Reshape', ['Feats', 'target_feats_shape_const'], ['Feats_Reshaped'], name='ReshapeFeats')

    # 2. Mul (Broadcasting)
    node_mul = helper.make_node('Mul', ['Feats_Reshaped', 'NBHDMap'], ['Mul_Out'], name='BroadcastMul')

    # 3. Conv 1x1 (Summation)
    node_conv_sum = helper.make_node('Conv', ['Mul_Out', 'conv_sum_weights'], ['Sum_Out'], kernel_shape=[1, 1], name='SumAsConv')

    # 4. Reshape (Restore Batch)
    node_reshape_2 = helper.make_node('Reshape', ['Sum_Out', 'target_featsinmap_shape_const'], ['Intermediate_Map'], name='ReshapeFeatsInMap')

    # 5. Final Conv 3x3
    # Connects to 'Conv_Out_PreBN' instead of 'Output'
    node_conv_final = helper.make_node(
        'Conv', 
        inputs=['Intermediate_Map', 'final_conv_w'], 
        outputs=['Conv_Out_PreBN'], 
        kernel_shape=[3, 3], strides=[3, 3], pads=[0, 0, 0, 0], 
        name='FinalStride3Conv'
    )

    # 6. Batch Normalization
    # Inputs: X, scale, bias, mean, var
    node_bn = helper.make_node(
        'BatchNormalization',
        inputs=['Conv_Out_PreBN', 'bn_scale', 'bn_bias', 'bn_mean', 'bn_var'],
        outputs=['BN_Out'],
        epsilon=1e-5,
        momentum=0.9,
        name='BatchNorm'
    )

    # 7. ReLU
    # Connects BN_Out to the final Output
    node_relu = helper.make_node(
        'Relu',
        inputs=['BN_Out'],
        outputs=['Output'],
        name='ReluActivation'
    )

    # --- 5. Build Graph ---
    graph_def = helper.make_graph(
        nodes=[node_reshape_1, node_mul, node_conv_sum, node_reshape_2, node_conv_final, node_bn, node_relu],
        name='SubmConvBNReluGraph',
        inputs=[feats, nbhd_map],
        outputs=[output],
        initializer=[
            new_feats_shape_tensor, featsinmap_shape_tensor, 
            sum_weights, final_conv_weights,
            bn_scale, bn_bias, bn_mean, bn_var
        ]
    )

    # --- 6. Save ---
    model_def = helper.make_model(graph_def, opset_imports=[helper.make_opsetid("", 14)])
    onnx.checker.check_model(model_def)
    onnx.save(model_def, output_path)
    print(f"Model generated: {output_path}")

# --- Part 2: The Testing Code ---
def test_model(model_path="fp16_Subm_Mul_Conv_BN_ReLU.onnx"):
    # 1. Create the Inference Session
    # Note: We use CPUExecutionProvider for standard testing.
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

    # 2. Generate Random Input Data (FP16)
    # Using small range random numbers to avoid FP16 overflow during summation
    #input_feats = np.random.uniform(0, 0.5, size=(1, 16, 128, 1)).astype(np.float16)
    #input_nbhd  = np.random.uniform(0, 0.5, size=(1, 128, 64, 64)).astype(np.float16)
    input_feats = np.arange(128, dtype=np.float16).reshape(1, 1, 128, 1)
    input_feats = np.tile(input_feats, (1, 16, 1, 1))
    # --- 2. Deterministic NBHD Map ---
    # Shape: (1, 128, 64, 64)
    # Pattern: Sparse '1's laid out in a grid with stride 4.
    input_nbhd = np.zeros((1, 128, 64, 64), dtype=np.float16)
    # Generate indices for the pattern
    channels = np.arange(128)
    # x goes 0, 4, 8...60, 0, 4... (Wraps every 16 items)
    x_coords = (channels % 16) * 4
    # y goes 0, 0...0, 4, 4... (Increments every 16 items)
    y_coords = (channels // 16) * 4
    # Assign 1s at the specific (channel, y, x) coordinates
    input_nbhd[0, channels, y_coords, x_coords] = 1.0

    # 3. Run ONNX Inference
    onnx_outputs = session.run(
        ['Output'],
        {'Feats': input_feats, 'NBHDMap': input_nbhd}
    )
    onnx_result = onnx_outputs[0]

    # 4. Run NumPy Verification (The "Ground Truth")
    print("\nRunning NumPy verification...")
    
    # Step A: Reshape Feats
    # (1, 16, 128, 1) -> (16, 128, 1, 1)
    np_feats_reshaped = input_feats.reshape(16, 128, 1, 1)
    
    # Step B: Broadcast Multiply
    # (16, 128, 1, 1) * (1, 128, 64, 64) -> (16, 128, 64, 64)
    np_mul = np_feats_reshaped * input_nbhd
    
    # Step C: Summation (Simulating 1x1 Conv with weights of 1.0)
    # Sum over axis 1 (channels). Keepdims=True to match Conv output (N, C, H, W) -> (16, 1, 64, 64)
    np_sum = np.sum(np_mul, axis=1, keepdims=True).astype(np.float16)

    expected_result = np_sum.reshape(1, 16, 64, 64)


    # 5. Compare Results
    print(f"ONNX Output Shape:   {onnx_result.shape}")
    print(f"Numpy Output Shape:  {expected_result.shape}")
    
    # Use allclose with a tolerance suitable for float16
    # FP16 has lower precision, so we allow a slightly looser tolerance
    is_close = np.allclose(onnx_result, expected_result, rtol=1e-2, atol=1e-2)
    
    print("-" * 30)
    if is_close:
        print("SUCCESS: ONNX output matches NumPy calculation.")
        print(f"Max difference: {np.max(np.abs(onnx_result - expected_result))}")
        diff = np.abs(onnx_result - expected_result)
        print(f"Mean difference: {np.mean(diff)}")

    else:
        print("FAILURE: Output mismatch.")
        diff = np.abs(onnx_result - expected_result)
        print(f"Max difference: {np.max(diff)}")
        print(f"Mean difference: {np.mean(diff)}")
    
    print(onnx_result[0,0,0,:])

if __name__ == "__main__":
    # Generate the model first
    create_full_block_model()
    
    # Test the model
    test_model()