import numpy as np
import random

def verify_dla_with_reference(engine_path="dla_128_1024.engine"):
    print(f"--- Engine vs. ONNX Reference Verification ---")

    # 1. REGENERATE ONNX WEIGHTS 
    print("Regenerating reference numpy array...")
    K_OUT, C_IN = 1024, 128
    total_elements = K_OUT * C_IN
    weight_data_raw = np.arange(1, total_elements + 1, dtype=np.float32)
    ref_weights_flat = (weight_data_raw * 0.001).astype(np.float16)
    ref_weights = ref_weights_flat.reshape(K_OUT, C_IN)

    # 2. READ ENGINE & DESCRAMBLE
    # Logic: K32_C16 
    DLA_ATOM = 16
    K_BLOCK_SIZE = 32 
    
    with open(engine_path, "rb") as f:
        data = f.read()

    # Find start
    pattern_val = ref_weights[0, 0] # 0.001 in FP16
    start_offset = data.find(pattern_val.tobytes())
    
    if start_offset == -1:
        print("Error: Could not locate weights.")
        return
        
    print(f"Weights found at offset: {start_offset}")
    
    # Read raw buffer
    raw_bytes = data[start_offset : start_offset + total_elements*2]
    flat_dla_data = np.frombuffer(raw_bytes, dtype=np.float16)
    
    # Reconstruct
    reconstructed = np.zeros((K_OUT, C_IN), dtype=np.float16) # Use FP16 container
    flat_idx = 0
    
    num_k_super = K_OUT // K_BLOCK_SIZE
    num_c_groups = C_IN // DLA_ATOM
    
    for k_super in range(num_k_super):
        for c_group in range(num_c_groups):
            for k_sub in range(K_BLOCK_SIZE):
                k_abs = (k_super * K_BLOCK_SIZE) + k_sub
                c_start = c_group * DLA_ATOM
                c_end = c_start + DLA_ATOM
                
                reconstructed[k_abs, c_start:c_end] = flat_dla_data[flat_idx : flat_idx + DLA_ATOM]
                flat_idx += DLA_ATOM

    # 3. COMPARE
    # Check strict equality (bit-exact match)
    mismatch = np.sum(reconstructed != ref_weights)
    
    print("\n--- Result ---")
    if mismatch == 0:
        print("SUCCESS: 100% Bit-Exact Match between DLA and Reference!")
    else:
        print(f"FAILURE: {mismatch} elements differ.")
        
    # 4. RANDOM SAMPLING
    print("\n--- Random Samples ---")
    for _ in range(3):
        k = random.randint(0, K_OUT-1)
        c = random.randint(0, C_IN-1)
        
        val_dla = reconstructed[k, c]
        val_ref = ref_weights[k, c]
        
        print(f"Coord [{k:>4}, {c:>3}] | DLA: {val_dla:<10} | Ref: {val_ref:<10} | {'MATCH' if val_dla == val_ref else 'DIFF'}")

    # 5. Check Important Elements
    print("\n--- Important Elements ---")
    print(f"Coord [{0:>4}, {0:>3}] | DLA: {reconstructed[0, 0]:<10} | Ref: {ref_weights[0, 0]:<10}")
    print(f"Coord [{0:>4}, {16:>3}] | DLA: {reconstructed[0, 16]:<10} | Ref: {ref_weights[0, 16]:<10}")
    print(f"Coord [{1:>4}, {0:>3}] | DLA: {reconstructed[1, 0]:<10} | Ref: {ref_weights[1, 0]:<10}")
    print(f"Coord [{31:>4}, {0:>3}] | DLA: {reconstructed[31, 0]:<10} | Ref: {ref_weights[31, 0]:<10}")
    print(f"Coord [{32:>4}, {0:>3}] | DLA: {reconstructed[32, 0]:<10} | Ref: {ref_weights[32, 0]:<10}")
    print(f"Coord [{1023:>4}, {127:>3}] | DLA: {reconstructed[1023, 127]:<10} | Ref: {ref_weights[1023, 127]:<10}")

if __name__ == "__main__":
    verify_dla_with_reference()