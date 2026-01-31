import onnx
from onnx import helper, TensorProto
import numpy as np

def create_dla_conv_128_1024():
    print("Generating DLA Model (128 -> 1024, 4x4 Image)...")

    # --- Dimensions ---
    # Perfect alignment for DLA (multiples of 32)
    N, C, H, W = 1, 128, 4, 4
    OutC = 1024
    
    # --- 1. Generate Input Data (FP16) ---
    # DLA native format is FP16. 
    # Size: 1 * 128 * 4 * 4 = 2048 elements
    input_data = np.zeros((N, C, H, W), dtype=np.float16)
    for c in range(C):
        input_data[0, c, :, :] = float(c + 1)
    input_data.tofile("input_128ch.bin")
    print(f"-> Created input binary: input_128ch.bin ({input_data.nbytes} bytes)")
    print(f"Check: Ch0={input_data[0,0,0,0]}, Ch1={input_data[0,1,0,0]}, Last={input_data[0,127,2,2]}")

    # --- 2. Define ONNX Tensors (FP16) ---
    input_info = helper.make_tensor_value_info(
        'Input', TensorProto.FLOAT16, [N, C, H, W]
    )
    
    output_info = helper.make_tensor_value_info(
        'Output', TensorProto.FLOAT16, [N, OutC, H, W]
    )

    # --- 3. Create Weights (1x1 Kernel) ---
    # Shape: [OutC, InC, kH, kW] = [1024, 128, 1, 1]
    weight_shape = [OutC, C, 1, 1]
    total_elements = OutC * C  # 131,072
    weight_data_raw = np.arange(1, total_elements + 1, dtype=np.float32)
    weight_data = (weight_data_raw * 0.001).astype(np.float16)

    # Weights must be an Initializer
    weight_initializer = helper.make_tensor(
        name='conv_weights',
        data_type=TensorProto.FLOAT16,
        dims=weight_shape,
        vals=weight_data.flatten().tolist()
    )

    # --- 4. Create Conv Node ---
    conv_node = helper.make_node(
        'Conv',
        inputs=['Input', 'conv_weights'],
        outputs=['Output'],
        kernel_shape=[1, 1],
        pads=[0, 0, 0, 0],
        strides=[1, 1],
        name='DLA_Conv_128_1024'
    )

    # --- 5. Assemble Graph ---
    graph_def = helper.make_graph(
        nodes=[conv_node],
        name='DLA_128_1024_Graph',
        inputs=[input_info],
        outputs=[output_info],
        initializer=[weight_initializer]
    )

    model_def = helper.make_model(
        graph_def, 
        producer_name='dla_test_gen',
        opset_imports=[helper.make_opsetid("", 13)]
    )

    filename = "dla_conv_128_1024.onnx"
    onnx.save(model_def, filename)
    print(f"-> Saved model: {filename}")

if __name__ == "__main__":
    create_dla_conv_128_1024()