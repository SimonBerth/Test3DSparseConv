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

def calculate_neighborhood_occupancy():
    bin_files = glob.glob(DATA_PATH)
    if len(bin_files) == 0:
        print(f"No files found at {DATA_PATH}.")
        return

    print(f"Found {len(bin_files)} samples. Calculating occupancy...")

    grid_size = (POINT_CLOUD_RANGE[3:] - POINT_CLOUD_RANGE[:3]) / VOXEL_SIZE
    grid_size = np.round(grid_size).astype(np.int64)
    spatial_shape = [grid_size[2], grid_size[1], grid_size[0]]
    
    voxel_generator = spconv_utils.PointToVoxel(
        vsize_xyz=VOXEL_SIZE,
        coors_range_xyz=POINT_CLOUD_RANGE,
        num_point_features=4,
        max_num_voxels=MAX_VOXELS,
        max_num_points_per_voxel=MAX_POINTS_PER_VOXEL,
        device=torch.device("cuda")
    )

    kernel_volume = KERNEL_SIZE ** 3
    kernel_occupancy_counts = torch.zeros(kernel_volume, dtype=torch.float32, device="cuda")
    total_active_voxels = 0

    for file_path in tqdm(bin_files):
        try:
            points = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
            points_tensor = torch.from_numpy(points).cuda()
            _, voxel_coords, _ = voxel_generator(points_tensor)

            batch_idx = torch.zeros((voxel_coords.shape[0], 1), dtype=torch.int32, device="cuda")
            indices = torch.cat([batch_idx, voxel_coords], dim=1).int()

            # Call Spconv Ops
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

            # --- FIX: USE PAIR INDICES INSTEAD OF MASK ---
            # res[1] is 'pair_indices'. 
            # It contains the mapping: [2, KernelVolume, NumActiveVoxels]
            # index 0: input indices
            # index 1: output indices
            # A value of -1 means "no neighbor" at this kernel position.
            pair_indices = res[1]

            # Check for valid connections (index != -1)
            # We look at pair_indices[0] (input indices).
            # Shape becomes [KernelVolume, NumActiveVoxels]
            valid_neighbors_mask = (pair_indices[0] != -1)

            # Sum across all voxels to get count per kernel position
            # Shape: [KernelVolume]
            counts = valid_neighbors_mask.sum(dim=-1).float()
            
            kernel_occupancy_counts += counts
            total_active_voxels += indices.shape[0]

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