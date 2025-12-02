# datasets/semantic_kitti.py

import os
import numpy as np
from torch.utils.data import Dataset
import torch

__all__ = ['SemanticKITTI']


class _SemanticKITTIDataset(Dataset):
    def __init__(self, root, num_points, split='train', 
                 with_normalized_coords=True, 
                 sequences=None,
                 voxel_size=0.05,
                 max_voxels=84000):
        """
        :param root: directory path to SemanticKITTI dataset (sequences folder)
        :param num_points: number of points to sample for each scene
        :param split: 'train' or 'test'
        :param with_normalized_coords: whether include normalized coords (default: True)
        :param sequences: list of sequence IDs to use (e.g., ['00', '01', '02'])
        :param voxel_size: voxel size for voxelization (default: 0.05m)
        :param max_voxels: maximum number of voxels (default: 84000)
        """
        assert split in ['train', 'test']
        self.root = root
        self.split = split
        self.num_points = num_points
        self.with_normalized_coords = with_normalized_coords
        self.voxel_size = voxel_size
        self.max_voxels = max_voxels
        
        # Default sequences for train/test
        if sequences is None:
            if split == 'train':
                sequences = ['00', '01', '02', '03', '04']
            else:
                sequences = ['08']
        
        self.sequences = sequences
        
        # Load label mapping (same as RPVNet)
        self.label_name_mapping = {
            0: 'unlabeled', 1: 'outlier', 10: 'car', 11: 'bicycle',
            13: 'bus', 15: 'motorcycle', 16: 'on-rails', 18: 'truck',
            20: 'other-vehicle', 30: 'person', 31: 'bicyclist',
            32: 'motorcyclist', 40: 'road', 44: 'parking',
            48: 'sidewalk', 49: 'other-ground', 50: 'building',
            51: 'fence', 52: 'other-structure', 60: 'lane-marking',
            70: 'vegetation', 71: 'trunk', 72: 'terrain',
            80: 'pole', 81: 'traffic-sign', 99: 'other-object',
            252: 'moving-car', 253: 'moving-bicyclist', 254: 'moving-person',
            255: 'moving-motorcyclist', 256: 'moving-on-rails',
            257: 'moving-bus', 258: 'moving-truck', 259: 'moving-other-vehicle'
        }
        
        self.kept_labels = [
            'road', 'sidewalk', 'parking', 'other-ground', 'building',
            'car', 'truck', 'bicycle', 'motorcycle', 'other-vehicle',
            'vegetation', 'trunk', 'terrain', 'person', 'bicyclist',
            'motorcyclist', 'fence', 'pole', 'traffic-sign'
        ]
        
        # Build label mapping
        self.label_map = np.zeros(260, dtype=np.int64)
        reverse_label_name_mapping = {}
        cnt = 0
        for label_id in self.label_name_mapping:
            if label_id > 250:
                label_name = self.label_name_mapping[label_id].replace('moving-', '')
                if label_name in self.kept_labels:
                    self.label_map[label_id] = reverse_label_name_mapping.get(label_name, cnt)
                else:
                    self.label_map[label_id] = 255
            elif label_id == 0:
                self.label_map[label_id] = 255
            else:
                label_name = self.label_name_mapping[label_id]
                if label_name in self.kept_labels:
                    self.label_map[label_id] = cnt
                    reverse_label_name_mapping[label_name] = cnt
                    cnt += 1
                else:
                    self.label_map[label_id] = 255
        
        self.num_classes = cnt
        
        # Collect all files
        self.files = []
        for seq in self.sequences:
            velodyne_dir = os.path.join(self.root, seq, 'velodyne')
            if not os.path.exists(velodyne_dir):
                continue
            seq_files = sorted(os.listdir(velodyne_dir))
            for f in seq_files:
                if f.endswith('.bin'):
                    self.files.append(os.path.join(velodyne_dir, f))
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, index):
        # Load point cloud
        with open(self.files[index], 'rb') as f:
            points = np.fromfile(f, dtype=np.float32).reshape(-1, 4)  # x, y, z, reflectivity
        
        # Load labels
        label_file = self.files[index].replace('velodyne', 'labels').replace('.bin', '.label')
        if os.path.exists(label_file):
            with open(label_file, 'rb') as f:
                all_labels = np.fromfile(f, dtype=np.int32).reshape(-1)
        else:
            all_labels = np.zeros(points.shape[0], dtype=np.int32)
        
        # Map labels
        labels = self.label_map[all_labels & 0xFFFF].astype(np.int64)
        
        # Filter out invalid labels (255)
        valid_mask = labels != 255
        points = points[valid_mask]
        labels = labels[valid_mask]
        
        # Data augmentation (training only)
        if self.split == 'train':
            # Random rotation around Z-axis
            angle = np.random.uniform(0, 2 * np.pi)
            rot_mat = np.array([
                [np.cos(angle), np.sin(angle), 0],
                [-np.sin(angle), np.cos(angle), 0],
                [0, 0, 1]
            ])
            points[:, :3] = points[:, :3] @ rot_mat.T
            
            # Random scaling
            scale = np.random.uniform(0.95, 1.05)
            points[:, :3] *= scale
        
        # Normalize coordinates
        xyz = points[:, :3]
        xyz_min = xyz.min(0, keepdims=True)
        xyz_norm = xyz - xyz_min
        
        # Get room dimensions for global normalization
        xyz_max = xyz.max(0, keepdims=True)
        max_room_x = xyz_max[0, 0]
        max_room_y = xyz_max[0, 1]
        max_room_z = xyz_max[0, 2]
        
        # Voxelization (optional, for consistency with RPVNet)
        if self.split == 'train' and len(xyz_norm) > self.max_voxels:
            # Random sample voxels
            voxel_coords = np.round(xyz_norm / self.voxel_size).astype(np.int32)
            unique_voxels, inverse_indices = np.unique(voxel_coords, axis=0, return_inverse=True)
            
            if len(unique_voxels) > self.max_voxels:
                selected_indices = np.random.choice(len(unique_voxels), self.max_voxels, replace=False)
                mask = np.isin(inverse_indices, selected_indices)
                points = points[mask]
                labels = labels[mask]
                xyz = xyz[mask]
                xyz_norm = xyz_norm[mask]
        
        # Sample fixed number of points
        num_available = len(points)
        if num_available >= self.num_points:
            indices = np.random.choice(num_available, self.num_points, replace=False)
        else:
            indices = np.random.choice(num_available, self.num_points, replace=True)
        
        points = points[indices]
        labels = labels[indices]
        xyz = xyz[indices]
        xyz_norm = xyz_norm[indices]
        
        # Build features similar to S3DIS format
        # Format: [x_local, y_local, z, reflectivity, x_norm, y_norm, z_norm]
        # Or: [x_local, y_local, z, reflectivity] if without normalized coords
        
        x_local = xyz_norm[:, 0:1]
        y_local = xyz_norm[:, 1:2]
        z_local = xyz_norm[:, 2:3]
        reflectivity = points[:, 3:4]
        
        if self.with_normalized_coords:
            x_norm = xyz[:, 0:1] / max_room_x if max_room_x > 0 else xyz[:, 0:1]
            y_norm = xyz[:, 1:2] / max_room_y if max_room_y > 0 else xyz[:, 1:2]
            z_norm = xyz[:, 2:3] / max_room_z if max_room_z > 0 else xyz[:, 2:3]
            
            # Stack features: [x_local, y_local, z_local, reflectivity, x_norm, y_norm, z_norm]
            features = np.concatenate([
                x_local, y_local, z_local, reflectivity,
                x_norm, y_norm, z_norm
            ], axis=1).T  # (7, num_points)
        else:
            # Stack features: [x_local, y_local, z_local, reflectivity]
            features = np.concatenate([
                x_local, y_local, z_local, reflectivity
            ], axis=1).T  # (4, num_points)
        
        return features.astype(np.float32), labels.astype(np.int64)


class SemanticKITTI(dict):
    def __init__(self, root, num_points, split=None, 
                 with_normalized_coords=True,
                 sequences=None,
                 voxel_size=0.05,
                 max_voxels=84000):
        super().__init__()
        if split is None:
            split = ['train', 'test']
        elif not isinstance(split, (list, tuple)):
            split = [split]
        
        for s in split:
            self[s] = _SemanticKITTIDataset(
                root=root, 
                num_points=num_points, 
                split=s,
                with_normalized_coords=with_normalized_coords,
                sequences=sequences[s] if isinstance(sequences, dict) else sequences,
                voxel_size=voxel_size,
                max_voxels=max_voxels
            )