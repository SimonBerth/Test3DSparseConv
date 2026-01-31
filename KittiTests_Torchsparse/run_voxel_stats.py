import numpy as np
import glob
from tqdm import tqdm
import torch



# ================= CONFIGURATION =================
# Standard KITTI Point Cloud Range: [x_min, y_min, z_min, x_max, y_max, z_max]
POINT_CLOUD_RANGE = torch.tensor([0, -40, -3, 70.4, 40, 1], dtype=torch.float32)

# Standard Voxel Size : VoxelNet / SECOND / PV-RCNN (3D Voxels)
VOXEL_SIZE = torch.tensor([0.05, 0.05, 0.1], dtype=torch.float32)

# Path to KITTI training LIDAR files
DATA_PATH = "/home/simon/Bureau/NAS_Kitti/kitti/training/velodyne/*.bin" 
# =================================================

def calculate_voxel_stats():
    # 1. Find all files
    bin_files = glob.glob(DATA_PATH)
    if len(bin_files) == 0:
        print(f"No files found at {DATA_PATH}. Please check the path.")
        return

    print(f"Found {len(bin_files)} point clouds. Starting voxelization...")
    
    # 2. Generate voxel using Torch
    voxel_counts = []

    # Pre-calculate ranges and voxel sizes as tensors for speed
    pc_range_min = POINT_CLOUD_RANGE[:3].cuda()
    pc_range_max = POINT_CLOUD_RANGE[3:].cuda()
    voxel_size = VOXEL_SIZE.cuda()
    
    # 3. Iterate through dataset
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
                voxel_counts.append(0)
                continue

            # B. Coordinate Calculation
            # 1. Calculate grid coordinates: floor((points - min) / voxel_size)
            coords = ((points[:, :3] - pc_range_min) / voxel_size).floor().int()

            # 2. Find Unique Voxels
            unique_coords, inverse_indices, counts = torch.unique(coords, sorted=True, return_inverse=True, return_counts=True, dim=0)

            # The number of valid voxels is the number of rows in the unique tensor
            num_valid_voxels = unique_coords.size(0)
            voxel_counts.append(num_valid_voxels)

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    # 4. Calculate Statistics
    if not voxel_counts:
        print("No voxels generated.")
        return
    
    voxel_counts = torch.tensor(voxel_counts, dtype=torch.float32).cuda()
    
    print("\n" + "="*40)
    print(f"VOXEL STATISTICS (Size: {VOXEL_SIZE})")
    print("="*40)
    print(f"Total Frames: {len(voxel_counts)}")
    print(f"Max Voxels:   {torch.max(voxel_counts)}")
    print(f"Average:      {torch.mean(voxel_counts):.2f}")
    print(f"Median:       {torch.median(voxel_counts)}")
    print(f"Min Voxels:   {torch.min(voxel_counts)}")
    print("-" * 40)
    
    # Recommendation Logic
    print("RECOMMENDATION FOR CONFIG:")
    print(f"For training, you usually want to cover >99% of cases.")
    p99 = torch.quantile(voxel_counts, 0.999)
    print(f"99.9th Percentile: {p99:.0f}")
    print(f"Set 'max_number_of_voxels': {int(p99) + 1000} (safe buffer)")

if __name__ == "__main__":
    calculate_voxel_stats()