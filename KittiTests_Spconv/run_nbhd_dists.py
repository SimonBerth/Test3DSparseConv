import numpy as np
import glob
import torch
from tqdm import tqdm
import os
import spconv.pytorch.utils as spconv_utils
from spconv.pytorch import ops, ConvAlgo

# ================= CONFIGURATION =================
POINT_CLOUD_RANGE = np.array([0, -40, -3, 70.4, 40, 1], dtype=np.float32)
VOXEL_SIZE = np.array([0.05, 0.05, 0.1], dtype=np.float32)
DATA_PATH = os.path.expanduser("~/Bureau/NAS_Kitti/3DConvComp/OpenPCDet/data/kitti/training/velodyne/*.bin")
MAX_VOXELS = 200000 
MAX_POINTS_PER_VOXEL = 5 
KERNEL_SIZE = 3 
# =================================================

def calculate_neighbor_distances():
    bin_files = glob.glob(DATA_PATH)
    if len(bin_files) == 0:
        print(f"No files found at {DATA_PATH}.")
        return

    print(f"Found {len(bin_files)} samples. Calculating memory distances...")

    # Calculate grid size
    grid_size = (POINT_CLOUD_RANGE[3:] - POINT_CLOUD_RANGE[:3]) / VOXEL_SIZE
    grid_size = np.round(grid_size).astype(np.int64)
    spatial_shape = [grid_size[2], grid_size[1], grid_size[0]]
    
    # Setup Voxel Generator
    voxel_generator = spconv_utils.PointToVoxel(
        vsize_xyz=VOXEL_SIZE,
        coors_range_xyz=POINT_CLOUD_RANGE,
        num_point_features=4,
        max_num_voxels=MAX_VOXELS,
        max_num_points_per_voxel=MAX_POINTS_PER_VOXEL,
        device=torch.device("cuda")
    )

    # List to store all valid distances (on CPU to save VRAM)
    all_valid_diffs = []
    
    # The center of a 3x3x3 kernel (indices 0..26) is index 13
    CENTER_KERNEL_IDX = (KERNEL_SIZE**3) // 2  # 13

    for file_path in tqdm(bin_files):
        try:
            points = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
            points_tensor = torch.from_numpy(points).cuda()
            _, voxel_coords, _ = voxel_generator(points_tensor)

            batch_idx = torch.zeros((voxel_coords.shape[0], 1), dtype=torch.int32, device="cuda")
            indices = torch.cat([batch_idx, voxel_coords], dim=1).int()

            # Call Spconv Ops to get pair indices
            res = ops.get_indice_pairs(
                indices=indices,
                batch_size=1,
                spatial_shape=spatial_shape,
                algo=ConvAlgo.Native, 
                ksize=[KERNEL_SIZE, KERNEL_SIZE, KERNEL_SIZE],
                stride=[1, 1, 1],
                padding=[0, 0, 0],
                dilation=[1, 1, 1],
                out_padding=[0, 0, 0],
                subm=True
            )

            # res[1] shape: [2, 27, NumVoxels]
            # We care about input indices (res[1][0])
            matrix = res[1][0] 

            # 1. Get the center voxel indices (Row 13)
            # Shape: [NumVoxels]
            center_vals = matrix[CENTER_KERNEL_IDX]

            # 2. Compute signed distances (Offsets)
            # Broadcast: [27, N] - [1, N]
            diffs = matrix - center_vals.unsqueeze(0)

            # 3. Create mask for valid data (ignore padding -1)
            valid_mask = (matrix != -1)

            # 4. Extract only valid differences
            current_valid_diffs = diffs[valid_mask]

            # 5. Move to CPU and store to avoid GPU OOM
            all_valid_diffs.append(current_valid_diffs.cpu())

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Skipping {file_path}: {e}")
            break

    # --- Aggregation and Computation ---
    if not all_valid_diffs:
        print("No valid data collected.")
        return

    print("\nAggregating data from all frames...")
    # Concatenate all CPU tensors into one massive 1D tensor
    full_data = torch.cat(all_valid_diffs)
    
    print(f"Total valid neighbor pairs analyzed: {len(full_data):,}")

    print("Computing statistics...")
    # Convert to float for mean calculation
    full_data_f = full_data.float()

    dist_min = full_data.min().item()
    dist_max = full_data.max().item()
    dist_mean = full_data_f.mean().item()
    dist_median = full_data.median().item()

    print("\n" + "="*50)
    print(f"MEMORY DISTANCE STATISTICS (Index Offset)")
    print("="*50)
    print(f"Min Distance:    {dist_min}")
    print(f"Max Distance:    {dist_max}")
    print(f"Mean Distance:   {dist_mean:.4f}")
    print(f"Median Distance: {dist_median}")
    print("="*50)

if __name__ == "__main__":
    calculate_neighbor_distances()    