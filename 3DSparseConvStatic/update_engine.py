import numpy as np
import shutil
import os

def patch_dla_weights():
    # --- Configuration ---
    SRC_ENGINE = "dla_128_1024.engine"
    DST_ENGINE = "dla_128_1024_copy.engine"
    WEIGHT_OFFSET = 3690  # Determined from previous steps
    
    K_OUT = 1024
    C_IN = 128
    
    # DLA Layout Constants
    DLA_ATOM = 16
    K_BLOCK_SIZE = 32

    print(f"--- Patching DLA Engine ---")

    # 1. Create the NEW Weights (Linear Form)
    # Target: Concat of 4 Identity Matrices (128x128)
    # Total rows covered = 4 * 128 = 512.
    # The remaining 512 rows (up to 1024) will remain Zeros.
    
    print("Generating 4x Stacked Identity Matrix...")
    weights_linear = np.zeros((K_OUT, C_IN), dtype=np.float16)
    
    for i in range(4):
        # Calculate start row for this block
        row_start = i * 128
        row_end = row_start + 128
        
        # Insert 128x128 Identity
        # This maps Input Ch 0 -> Output Ch (0, 128, 256, 384)
        weights_linear[row_start:row_end, :] = np.eye(128, dtype=np.float16)

    # 2. Swizzle Weights (Linear -> DLA Blocked)
    # Layout: K_Super(32) -> C_Group(16) -> K_Sub(32) -> Atom(16)
    
    print("Swizzling weights to DLA format...")
    swizzled_data = []
    
    num_k_super = K_OUT // K_BLOCK_SIZE # 32 blocks
    num_c_groups = C_IN // DLA_ATOM     # 8 groups
    
    for k_super in range(num_k_super):
        for c_group in range(num_c_groups):
            for k_sub in range(K_BLOCK_SIZE):
                
                # Logical Coordinates
                k_abs = (k_super * K_BLOCK_SIZE) + k_sub
                c_start = c_group * DLA_ATOM
                c_end = c_start + DLA_ATOM
                
                # Extract Atom (16 floats)
                atom = weights_linear[k_abs, c_start:c_end]
                swizzled_data.append(atom)
    
    # Flatten to bytes
    swizzled_bytes = np.concatenate(swizzled_data).tobytes()
    expected_size = K_OUT * C_IN * 2
    
    if len(swizzled_bytes) != expected_size:
        print(f"Error: Swizzled size {len(swizzled_bytes)} != Expected {expected_size}")
        return

    # 3. Write to File
    print(f"Creating copy: {DST_ENGINE}")
    if not os.path.exists(SRC_ENGINE):
        print(f"Error: Source {SRC_ENGINE} not found.")
        return
        
    shutil.copy(SRC_ENGINE, DST_ENGINE)
    
    print(f"Patching binary at offset {WEIGHT_OFFSET}...")
    with open(DST_ENGINE, "r+b") as f:
        f.seek(WEIGHT_OFFSET)
        f.write(swizzled_bytes)
        
    print("Patch Complete.")

if __name__ == "__main__":
    patch_dla_weights()