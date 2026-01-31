import torch
import numpy as np
import spconv.pytorch.utils as spconv_utils
from spconv.pytorch import ops, ConvAlgo
import os

# ================= SETUP =================
# (Same config as before)
POINT_CLOUD_RANGE = np.array([0, -40, -3, 70.4, 40, 1], dtype=np.float32)
VOXEL_SIZE = np.array([0.05, 0.05, 0.1], dtype=np.float32)
# Ensure file path is correct
FILE_PATH = os.path.expanduser("~/Bureau/NAS_Kitti/3DConvComp/OpenPCDet/data/kitti/training/velodyne/000000.bin")
MAX_VOXELS = 200000 
KERNEL_SIZE = 3

def test_implicit_gemm_structure():
    if not os.path.exists(FILE_PATH):
        print("File not found.")
        return

    # 1. Voxelization
    points = np.fromfile(FILE_PATH, dtype=np.float32).reshape(-1, 4)
    points_tensor = torch.from_numpy(points).cuda()
    
    # Correct Grid Size (Ceil)
    grid_size = np.ceil((POINT_CLOUD_RANGE[3:] - POINT_CLOUD_RANGE[:3]) / VOXEL_SIZE).astype(np.int64)
    spatial_shape = [grid_size[2], grid_size[1], grid_size[0]]

    voxel_generator = spconv_utils.PointToVoxel(
        vsize_xyz=VOXEL_SIZE,
        coors_range_xyz=POINT_CLOUD_RANGE,
        num_point_features=4,
        max_num_voxels=MAX_VOXELS,
        max_num_points_per_voxel=5,
        device=torch.device("cuda")
    )
    
    _, voxel_coords, _ = voxel_generator(points_tensor)
    batch_idx = torch.zeros((voxel_coords.shape[0], 1), dtype=torch.int32, device="cuda")
    indices = torch.cat([batch_idx, voxel_coords], dim=1).int()

    print(f"Num Active Voxels: {indices.shape[0]}")

    # 2. Call Implicit GEMM Indice Generation
    # Note: We specifically call the 'implicit_gemm' variant
    # It returns a different tuple structure than 'get_indice_pairs'
    res = ops.get_indice_pairs_implicit_gemm(
        indices=indices,
        batch_size=1,
        spatial_shape=spatial_shape,
        algo=ConvAlgo.MaskImplicitGemm, # The standard modern algo
        ksize=[3, 3, 3],
        stride=[1, 1, 1],
        padding=[0, 0, 0],
        dilation=[1, 1, 1],
        out_padding=[0, 0, 0],
        subm=True # Submanifold (Input coords == Output coords)
    )

    # ================= INSPECTING THE OUTPUT =================
    # The return tuple for MaskImplicitGemm is typically:
    # (out_inds, num_inds_per_loc, pair_fwd, pair_bwd, pair_mask, mask_argsort)
    
    out_inds = res[0]           # The reordered output coordinates
    num_inds_per_loc = res[1]   # How many pairs exist for each kernel offset (0..26)
    pair_fwd = res[2]           # The Input Indices (Gather indices)
    pair_bwd = res[3]           # The Output Indices (Scatter indices)
    pair_mask_fwd_splits = res[4]
    pair_mask_bwd_splits = res[5]
    mask_argsort_fwd_splits = res[6]
    mask_argsort_bwd_splits = res[7]
    masks = res[8]
    # pair_mask and mask_argsort are for skipping zero-computations
    
    print("\n--- STRUCTURE ANALYSIS ---")
    print(f"1. out_inds shape:         {out_inds.shape}")
    print(f"2. num_inds_per_loc shape: {num_inds_per_loc.shape}")
    print(f"3. pair_fwd shape:         {pair_fwd.shape}")
    print(f"4. pair_bwd shape:         {pair_bwd.shape}")


    print("\n--- DATA INTERPRETATION ---")
    print(f"Counts per kernel offset (first 5): {num_inds_per_loc[:].tolist()}")
    print(f"Total pairs (Sum of counts):        {num_inds_per_loc.sum().item()}")
    print(f"Total pairs (pair_fwd size):        {pair_fwd.shape[0]}")
    
    # 3. Demonstration of the Gather-Mul-Scatter Logic
    print("\n--- HOW TO USE FOR GATHER-MUL-SCATTER ---")
    torch.set_printoptions(profile="full")
    print(pair_fwd[:,:10])
    print(pair_fwd.shape)

    print(out_inds[:10])
    # Implicit GEMM stores pairs as a FLATTENED list, ordered by Kernel Offset.
    # To process Kernel Offset 'k', you slice the pair_fwd/bwd tensors.
    
    start_idx = 0
    
    # Let's inspect Kernel Offset 13 (Center) and 0 (Neighbor)
    for k in [0, 13]:
        count = num_inds_per_loc[k].item()
        end_idx = start_idx + count
        
        # SLICE the globally flattened array
        # These are the gather/scatter indices SPECIFICALLY for kernel weight k
        current_k_in_indices = pair_fwd[start_idx : end_idx]
        current_k_out_indices = pair_bwd[start_idx : end_idx]
        
        print(f"\nKernel Offset {k}:")
        print(f"  Range in pair list: [{start_idx} : {end_idx}]")
        print(f"  Num pairs: {count}")
        
        if count > 0:
            print(f"  First Pair: Input(Neighbor)={current_k_in_indices[0].item()} -> Output(Center)={current_k_out_indices[0].item()}")
            
            # Verify Geometry
            p_in = out_inds[current_k_in_indices[0]].cpu().numpy()
            p_out = out_inds[current_k_out_indices[0]].cpu().numpy()
            print(f"  Geometry Check: {p_in[1:]} - {p_out[1:]} = {p_in[1:] - p_out[1:]}")

        # Move pointer for next kernel offset
        # Note: In reality, you would iterate k=0..26 accumulating this start_idx
        # For this print loop, we can't easily jump to 13 without summing 0..12
        if k == 0: 
            # Manually advance to 13 for demonstration
            start_idx = num_inds_per_loc[:13].sum().item()

if __name__ == "__main__":
    test_implicit_gemm_structure()