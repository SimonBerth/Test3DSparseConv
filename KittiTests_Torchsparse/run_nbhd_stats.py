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

def calculate_neighborhood_occupancy():
    # Find all files
    bin_files = glob.glob(DATA_PATH)
    if len(bin_files) == 0:
        print(f"No files found at {DATA_PATH}.")
        return

    print(f"Found {len(bin_files)} samples. Calculating occupancy...")

    # Pre-calculate ranges and voxel sizes as tensors for speed
    pc_range_min = POINT_CLOUD_RANGE[:3].cuda()
    pc_range_max = POINT_CLOUD_RANGE[3:].cuda()
    voxel_size = VOXEL_SIZE.cuda()

    # Initailize parameters for neighborhood occupancy calculation
    kernel_volume = KERNEL_SIZE ** 3
    kernel_occupancy_counts = torch.zeros(kernel_volume, dtype=torch.float32, device="cuda")
    total_active_voxels = 0

    # Initialize stride and padding for submanifold convolution
    coords_max = ((pc_range_max-pc_range_min)/voxel_size).floor().int()
    #coords_max = coords_max.flip(-1)
    coords_max = torch.cat([torch.tensor([0],dtype=torch.int32,device=coords_max.device), coords_max])
    coords_min = torch.tensor((0, 0, 0, 0), dtype=torch.int, device="cuda")
    kernel_size = torch.tensor((KERNEL_SIZE, KERNEL_SIZE, KERNEL_SIZE), dtype=torch.int32, device="cuda")
    stride = torch.tensor((1, 1, 1), dtype=torch.int32, device="cuda")
    padding = torch.tensor((0, 0, 0), dtype=torch.int32, device="cuda")    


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

            # update kernel_map
            out_in_map = out[0]
            if len(out) != 1:
                coords = out[1]


            
            # --- FIX: USE PAIR INDICES INSTEAD OF MASK ---
            # Check for valid connections (index != -1)
            valid_neighbors_mask = (out_in_map != -1)

            # Sum across all voxels to get count per kernel position
            # Shape: [KernelVolume]
            counts = valid_neighbors_mask.sum(dim=0).float()

            kernel_occupancy_counts += counts
            total_active_voxels += coords.shape[0]
        

        except Exception as e:
            # Robust error printing
            import traceback
            traceback.print_exc()
            print(f"Skipping {file_path}: {e}")
            break

    # --- Visualization ---
    avg_occupancy = (kernel_occupancy_counts / total_active_voxels).cpu().numpy()
    
    print("\n" + "="*50)
    print(f"NEIGHBORHOOD OCCUPANCY (Probability a neighbor exists)")
    print("="*50)
    
    heatmap_3d = avg_occupancy.reshape(3, 3, 3)
    z_labels = ["Bottom (z-1)", "Middle (z=0)", "Top (z+1)"]

    for z in range(3):
        print(f"\n--- {z_labels[z]} ---")
        print("      x-1    x=0    x+1")
        for y in range(3):
            y_label = ["y-1", "y=0", "y+1"][y]
            row_vals = heatmap_3d[z, y, :]
            row_str = "  ".join([f"{v*100:5.1f}%" for v in row_vals])
            print(f"{y_label}:  {row_str}")

if __name__ == "__main__":
    calculate_neighborhood_occupancy()