import onnx
from onnx import helper, TensorProto
import numpy as np

def create_full_block_model(output_path="fp16_Subm_Mul.onnx"):
    # --- 1. Define Inputs ---
    feats = helper.make_tensor_value_info('Feats', TensorProto.FLOAT16, [1, 16, 64, 64])
    nbhd_map = helper.make_tensor_value_info('NBHDMap', TensorProto.FLOAT16, [1, 4096, 192, 192])

    # --- 2. Define Output ---
    # Shape remains (1, 16, 21, 21) as BN and ReLU do not change spatial dimensions
    output = helper.make_tensor_value_info('Output', TensorProto.FLOAT16, [1, 32, 64, 64])

    # --- 3. Define Constants (Initializers) ---

    # A. Reshape & Broadcast Helpers
    new_feats_shape_tensor = helper.make_tensor('target_feats_shape_const', TensorProto.INT64, [4], np.array([16, 4096, 1, 1], dtype=np.int64))
    featsinmap_shape_tensor = helper.make_tensor('target_featsinmap_shape_const', TensorProto.INT64, [4], np.array([1, 16, 192, 192], dtype=np.int64))
    
    # B. Conv Weights
    # 1x1 Sum weights (All ones)
    sum_weights = helper.make_tensor('conv_sum_weights', TensorProto.FLOAT16, [1, 8192, 1, 1], np.ones((1, 8192, 1, 1), dtype=np.float16).flatten())
    # 3x3 Final Conv weights (Random)
    conv1_weights = helper.make_tensor('conv1_w', TensorProto.FLOAT16, [32, 16, 3, 3], np.random.uniform(-0.1, 0.1, (32, 16, 3, 3)).astype(np.float16).flatten())

    # C. Batch Normalization Constants (for 16 channels)
    # Scale (Gamma) - initialized to 1.0
    bn_scale = helper.make_tensor('bn_scale', TensorProto.FLOAT16, [32], np.ones(32, dtype=np.float16).flatten())
    # Bias (Beta) - initialized to 0.0
    bn_bias = helper.make_tensor('bn_bias', TensorProto.FLOAT16, [32], np.zeros(32, dtype=np.float16).flatten())
    # Mean - initialized to 0.0
    bn_mean = helper.make_tensor('bn_mean', TensorProto.FLOAT16, [32], np.zeros(32, dtype=np.float16).flatten())
    # Variance - initialized to 1.0
    bn_var = helper.make_tensor('bn_var', TensorProto.FLOAT16, [32], np.ones(32, dtype=np.float16).flatten())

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
    node_conv1 = helper.make_node(
        'Conv', 
        inputs=['Intermediate_Map', 'conv1_w'], 
        outputs=['Conv1_Out'], 
        kernel_shape=[3, 3], strides=[3, 3], pads=[0, 0, 0, 0], 
        name='Conv1'
    )

    # 6. Batch Normalization
    # Inputs: X, scale, bias, mean, var
    node_bn = helper.make_node(
        'BatchNormalization',
        inputs=['Conv1_Out', 'bn_scale', 'bn_bias', 'bn_mean', 'bn_var'],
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
        nodes=[node_reshape_1, node_mul, node_conv_sum, node_reshape_2, node_conv1, node_bn, node_relu],
        name='SubmConvGraph',
        inputs=[feats, nbhd_map],
        outputs=[output],
        initializer=[
            new_feats_shape_tensor, featsinmap_shape_tensor, 
            sum_weights, conv1_weights,
            bn_scale, bn_bias, bn_mean, bn_var
        ]
    )

    # --- 6. Save ---
    model_def = helper.make_model(graph_def, opset_imports=[helper.make_opsetid("", 14)])
    onnx.checker.check_model(model_def)
    onnx.save(model_def, output_path)
    print(f"Model generated: {output_path}")

if __name__ == "__main__":
    create_full_block_model()