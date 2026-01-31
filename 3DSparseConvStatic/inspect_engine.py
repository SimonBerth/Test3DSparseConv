import tensorrt as trt
import sys

# Initialize the logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def inspect_engine(engine_path):
    print(f"Inspecting: {engine_path}")
    
    try:
        # Load the runtime
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            # Deserialize the engine
            engine = runtime.deserialize_cuda_engine(f.read())
            
            if not engine:
                print("Failed to load engine. Ensure you are using the correct GPU.")
                return

            print(f"\n--- Engine Tensors (TRT 10 Compatible) ---")
            
            # In TRT 10, use 'num_io_tensors' instead of 'num_bindings'
            n_io = engine.num_io_tensors
            
            for i in range(n_io):
                # Retrieve the name first
                name = engine.get_tensor_name(i)
                
                # Use the name to get other properties
                mode = engine.get_tensor_mode(name)
                shape = engine.get_tensor_shape(name)
                dtype = engine.get_tensor_dtype(name)
                
                # distinct Input vs Output
                if mode == trt.TensorIOMode.INPUT:
                    type_str = "Input"
                else:
                    type_str = "Output"
                
                print(f"Index {i}: {name} ({type_str})")
                print(f"  - Shape: {shape}")
                print(f"  - Dtype: {dtype}")
                print("-" * 20)

    except FileNotFoundError:
        print("Error: The file was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_engine.py <engine_file>")
    else:
        inspect_engine(sys.argv[1])