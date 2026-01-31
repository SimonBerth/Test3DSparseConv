import numpy as np
import glob
from tqdm import tqdm
import torch
import torchsparse

# ================= CONFIGURATION =================
# Standard KITTI Point Cloud Range: [x_min, y_min, z_min, x_max, y_max, z_max]
POINT_CLOUD_RANGE = torch.tensor([0, -40, -3, 70.4, 40, 1], dtype=torch.float32)

# Standard Voxel Size : VoxelNet / SECOND / PV-RCNN (3D Voxels)
VOXEL_SIZE = torch.tensor([0.05, 0.05, 0.1], dtype=torch.float32)

# Path to KITTI training LIDAR files
DATA_PATH = "/home/simon/Bureau/NAS_Kitti/kitti/training/velodyne/*.bin" 

KERNEL_SIZE = 3
# =================================================

def calculate_neighbor_distances():
    # Find all files
    bin_files = glob.glob(DATA_PATH)
    if len(bin_files) == 0:
        print(f"No files found at {DATA_PATH}.")
        return

    print(f"Found {len(bin_files)} samples. Calculating memory distances...")

    # Pre-calculate ranges and voxel sizes as tensors for speed
    pc_range_min = POINT_CLOUD_RANGE[:3].cuda()
    pc_range_max = POINT_CLOUD_RANGE[3:].cuda()
    voxel_size = VOXEL_SIZE.cuda()

    # Initailize parameters for neighborhood occupancy calculation
    kernel_volume = KERNEL_SIZE ** 3

    # Initialize stride and padding for submanifold convolution
    coords_max = ((pc_range_max-pc_range_min)/voxel_size).floor().int()
    #coords_max = coords_max.flip(-1)
    coords_max = torch.cat([torch.tensor([0],dtype=torch.int32,device=coords_max.device), coords_max])
    coords_min = torch.tensor((0, 0, 0, 0), dtype=torch.int, device="cuda")
    kernel_size = torch.tensor((KERNEL_SIZE, KERNEL_SIZE, KERNEL_SIZE), dtype=torch.int32, device="cuda")
    stride = torch.tensor((1, 1, 1), dtype=torch.int32, device="cuda")
    padding = torch.tensor((0, 0, 0), dtype=torch.int32, device="cuda") 

    # List to store all valid distances (on CPU to save VRAM)
    all_valid_diffs = []
    
    # The center of a 3x3x3 kernel (indices 0..26) is index 13
    CENTER_KERNEL_IDX = (KERNEL_SIZE**3) // 2  # 13

    for file_path in tqdm(bin_files):
        try:
             # Load Point Cloud (Raw KITTI binary)
            points_np = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
            # Convert to Tensor and move to GPU
            points = torch.from_numpy(points_np).cuda()

            # --- PRE-PROCESSING (ON GPU) ---

            # A. Filter points outside the Point Cloud Range
            mask = (
                (points[:, 0] >= pc_range_min[0]) & (points[:, 0] < pc_range_max[0]) &
                (points[:, 1] >= pc_range_min[1]) & (points[:, 1] < pc_range_max[1]) &
                (points[:, 2] >= pc_range_min[2]) & (points[:, 2] < pc_range_max[2])
            )
            points = points[mask]
            if points.shape[0] == 0:
                continue

            # B. Coordinate Calculation
            # 1. Calculate grid coordinates: floor((points - min) / voxel_size)
            coords = ((points[:, :3] - pc_range_min) / voxel_size).floor().int()
            # 2. Find Unique Voxels
            #coords = coords.flip(-1)
            unique_coords, inverse_indices, counts = torch.unique(coords, sorted=True, return_inverse=True, return_counts=True, dim=0)
            # 3. Prepare Sparse Coords
            # torchsparse expects coords shape [N, 4] -> (batch_idx, x, y, z)
            batch_idx = torch.zeros((unique_coords.shape[0], 1), dtype=torch.int32, device="cuda")
            sparse_coords = torch.cat([batch_idx, unique_coords], dim=1).int()

            # --- PRE-PROCESSING (ON GPU) ---

            # 1. Define kernel map parameters
            coords = sparse_coords.contiguous()

            hashmap_capacity = max(
                512, int(2 * coords.shape[0])
            )
            hashmap_keys = torch.zeros(
                hashmap_capacity, dtype=torch.int64, device=coords.device
            )
            to_insert = True
            hashmap_vals = torch.zeros(
                hashmap_capacity, dtype=torch.int32, device=coords.device
            )
            hashtable = torchsparse.backend.GPUHashTable(
                hashmap_keys, hashmap_vals
            )

            # 2. Build kernel map using torchsparse
            out = torchsparse.backend.build_kernel_map_subm_hashmap(
                hashtable,
                coords,
                coords_min,
                coords_max,
                kernel_size,
                stride,
                padding,
                to_insert,
            )

            # Update kernel_map
            out_in_map = out[0]
            if len(out) != 1:
                coords = out[1]

            # 1. Get the center voxel indices (Row 13)
            # Shape: [NumVoxels]
            center_vals = out_in_map[:,CENTER_KERNEL_IDX]
            
            # 2. Compute signed distances (Offsets)
            # Broadcast: [27, N] - [1, N]
            diffs = out_in_map - center_vals.unsqueeze(1)

            # 3. Create mask for valid data (ignore padding -1)
            valid_mask = (out_in_map != -1)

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
    dist_abs_mean = full_data_f.abs().mean().item()
    dist_abs_median = full_data.abs().median().item()
    dist_abs_sorted = full_data_f.abs().sort()


    print("\n" + "="*50)
    print(f"MEMORY DISTANCE STATISTICS (Index Offset)")
    print("="*50)
    print(f"Min Distance:    {dist_min}")
    print(f"Max Distance:    {dist_max}")
    print(f"Mean Absolute Distance:   {dist_abs_mean:.4f}")
    print(f"Median Absolute Distance: {dist_abs_median}")
    pos = int(0.995 * len(dist_abs_sorted[0]))
    print(f"99th Percentile Absolute Distance: {dist_abs_sorted[0][pos]}")
    print("="*50)

if __name__ == "__main__":
    calculate_neighbor_distances()    