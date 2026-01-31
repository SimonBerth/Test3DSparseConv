import numpy as np
import glob
from pathlib import Path
from tqdm import tqdm
import spconv.pytorch.utils as spconv_utils
import torch

# ================= CONFIGURATION =================
# Standard KITTI Point Cloud Range: [x_min, y_min, z_min, x_max, y_max, z_max]
POINT_CLOUD_RANGE = np.array([0, -40, -3, 70.4, 40, 1], dtype=np.float32)

# OPTION 1: Standard VoxelNet / SECOND / PV-RCNN (3D Voxels)
VOXEL_SIZE = np.array([0.05, 0.05, 0.1], dtype=np.float32)

# OPTION 2: PointPillars (Uncomment below for Pillars)
# VOXEL_SIZE = np.array([0.16, 0.16, 4], dtype=np.float32) 

# Path to your KITTI training LiDAR files
DATA_PATH = "/home/simon/Bureau/NAS_Kitti/3DConvComp/OpenPCDet/data/kitti/training/velodyne/*.bin" 

# Set a high limit to ensure we capture the true distribution (don't cap it yet)
MAX_VOXELS = 200000 
MAX_POINTS_PER_VOXEL = 5 
# =================================================

def calculate_voxel_stats():
    # 1. Find all files
    bin_files = glob.glob(DATA_PATH)
    if len(bin_files) == 0:
        print(f"No files found at {DATA_PATH}. Please check the path.")
        return

    print(f"Found {len(bin_files)} point clouds. Starting voxelization...")

    # 2. Initialize the Spconv Voxel Generator
    # This is the engine OpenPCDet uses internally
    voxel_generator = spconv_utils.PointToVoxel(
        vsize_xyz=VOXEL_SIZE,
        coors_range_xyz=POINT_CLOUD_RANGE,
        num_point_features=4, # x, y, z, intensity
        max_num_voxels=MAX_VOXELS,
        max_num_points_per_voxel=MAX_POINTS_PER_VOXEL,
        device=torch.device("cuda") # Must run on GPU for spconv
    )

    voxel_counts = []

    # 3. Iterate through dataset
    for file_path in tqdm(bin_files):
        # Load Point Cloud (Raw KITTI binary)
        points = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
        
        # Convert to Tensor and move to GPU
        points_tensor = torch.from_numpy(points).cuda()
        
        # Generate Voxels
        # The generator returns: voxels, coordinates, num_points_per_voxel
        try:
            _, voxel_coords, _ = voxel_generator(points_tensor)
            
            # The number of valid voxels is the length of the coordinates list
            num_valid_voxels = voxel_coords.shape[0]
            voxel_counts.append(num_valid_voxels)

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    # 4. Calculate Statistics
    voxel_counts = np.array(voxel_counts)
    
    print("\n" + "="*40)
    print(f"VOXEL STATISTICS (Size: {VOXEL_SIZE})")
    print("="*40)
    print(f"Total Frames: {len(voxel_counts)}")
    print(f"Max Voxels:   {np.max(voxel_counts)}")
    print(f"Average:      {np.mean(voxel_counts):.2f}")
    print(f"Median:       {np.median(voxel_counts)}")
    print(f"Min Voxels:   {np.min(voxel_counts)}")
    print("-" * 40)
    
    # Recommendation Logic
    print("RECOMMENDATION FOR CONFIG:")
    print(f"For training, you usually want to cover >99% of cases.")
    p99 = np.percentile(voxel_counts, 99.9)
    print(f"99.9th Percentile: {p99:.0f}")
    print(f"Set 'max_number_of_voxels': {int(p99) + 1000} (safe buffer)")

if __name__ == "__main__":
    calculate_voxel_stats()