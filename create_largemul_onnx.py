import onnx
from onnx import helper, TensorProto
import numpy as np

def create_large_broadcast_model(output_path="large_broadcast_mul.onnx"):
    # --- 1. Define Inputs (FP16) ---
    
    # Input 1: (16, 8192, 1, 1)
    # This acts as the "Feature Vector" per batch item
    input_feats = helper.make_tensor_value_info(
        'InputFeats',
        TensorProto.FLOAT16,
        [16, 8192, 1, 1]
    )

    # Input 2: (1, 8192, 128, 64)
    # This acts as the "Spatial Map" shared across the batch
    input_map = helper.make_tensor_value_info(
        'InputMap',
        TensorProto.FLOAT16,
        [1, 8192, 128, 64]
    )

    # --- 2. Define Output (FP16) ---
    
    # Broadcasting Logic:
    # Batch:   16 (from Feats) vs 1 (from Map)    -> Output 16
    # Channel: 8192 vs 8192                       -> Output 8192
    # Spatial: 1x1 (from Feats) vs 128x64 (from Map) -> Output 128x64
    
    output_result = helper.make_tensor_value_info(
        'Output',
        TensorProto.FLOAT16,
        [16, 8192, 128, 64]
    )

    # --- 3. Define Nodes ---

    # Element-wise Multiplication
    # ONNX automatically handles the broadcasting for dimensions with size 1
    mul_node = helper.make_node(
        'Mul',
        inputs=['InputFeats', 'InputMap'],
        outputs=['Output'],
        name='LargeBroadcastMul'
    )

    # --- 4. Build Graph ---
    graph_def = helper.make_graph(
        nodes=[mul_node],
        name='LargeScaleBroadcastGraph',
        inputs=[input_feats, input_map],
        outputs=[output_result],
        initializer=[] # No weights needed for pure arithmetic
    )

    # --- 5. Save Model ---
    model_def = helper.make_model(
        graph_def,
        producer_name='gemini-large-scale',
        opset_imports=[helper.make_opsetid("", 14)]
    )
    
    onnx.checker.check_model(model_def)
    onnx.save(model_def, output_path)
    print(f"Model saved to {output_path}")

if __name__ == "__main__":
    create_large_broadcast_model()