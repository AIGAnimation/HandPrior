"""
Hand Motion Generator Core
"""
import os
import sys
import pickle
import numpy as np
from pathlib import Path
import bpy

addon_dir = Path(__file__).parent
if str(addon_dir) not in sys.path:
    sys.path.insert(0, str(addon_dir))

torch = None
R = None
gaussian_filter1d = None

def ensure_dependencies():
    global torch, R, gaussian_filter1d
    
    if torch is None:
        try:
            import torch as _torch
            torch = _torch
        except ImportError:
            raise ImportError("PyTorch is required. Please install: pip install torch")
    
    if R is None:
        try:
            from scipy.spatial.transform import Rotation as _R
            R = _R
        except ImportError:
            raise ImportError("SciPy is required. Please install: pip install scipy")
    
    if gaussian_filter1d is None:
        try:
            from scipy.ndimage import gaussian_filter1d as _gf
            gaussian_filter1d = _gf
        except ImportError:
            raise ImportError("SciPy is required. Please install: pip install scipy")


from .utils.bvh_helper import Motion, clean_quat, remove_joints
from .utils import nn_transforms


class HandMotionGenerator:
    
    _instance = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def __init__(self):
        self.model = None
        self.device = None
        self.initialized = False
        
        self.addon_dir = Path(__file__).parent
        self.data_dir = self.addon_dir / 'data'
        
        self.model_path = self.data_dir / 'model_torchscript.pt'
        self.model_meta_path = self.data_dir / 'model_meta.json'
        self.config_path = self.data_dir / 'config.json'
        self.normalization_stats_path = self.data_dir / 'persona_T_normalization_stats_150.pkl'
        self.body_template_path = self.data_dir / 'persona_T_body.bvh'
        self.lh_template_path = self.data_dir / 'persona_T_lh.bvh'
        self.rh_template_path = self.data_dir / 'persona_T_rh.bvh'
        self.full_template_path = self.data_dir / 'persona_T.bvh'
        
        self.LEFT_HAND_NAME = 'LeftHand'
        self.RIGHT_HAND_NAME = 'RightHand'
        
        print('Loading BVH templates...')
        self.body_template = Motion.load_bvh(str(self.body_template_path))
        self.lh_template = Motion.load_bvh(str(self.lh_template_path))
        self.rh_template = Motion.load_bvh(str(self.rh_template_path))
        self.full_template = Motion.load_bvh(str(self.full_template_path))
        print('✓ Templates loaded')
    
    def initialize(self, device='cuda'):
        if self.initialized:
            return
        
        ensure_dependencies()
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f'Using device: {self.device}')
        
        print(f'Loading normalization stats...')
        with open(self.normalization_stats_path, 'rb') as f:
            stats = pickle.load(f)
        self.body_pos_mean = stats['body_pos_mean']
        self.body_pos_std = stats['body_pos_std']
        self.body_vel_mean = stats['body_vel_mean']
        self.body_vel_std = stats['body_vel_std']
        
        import json
        print('Loading model metadata...')
        with open(self.model_meta_path, 'r') as f:
            meta_info = json.load(f)
        
        self.window_size = meta_info['window_size']
        self.past_frame = meta_info['past_frame']
        self.future_frame = meta_info['future_frame']
        self.hand_feat_dim = meta_info['hand_feat_dim']
        self.body_feat_dim = meta_info['body_feat_dim']
        self.num_hand_joints = meta_info['num_hand_joints']
        self.num_body_joints = meta_info['num_body_joints']
        self.rot_req = meta_info['rot_req']
        self.rot_feat_dim = {'q': 4, '6d': 6, 'euler': 3}[self.rot_req]
        self.hand_joint_feat_dim = self.rot_feat_dim
        self.body_joint_feat_dim = 3 + 3 + 4
        
        print(f'Loading TorchScript model from {self.model_path}...')
        print('(This may take a moment on first load)')
        
        self.model = torch.jit.load(str(self.model_path), map_location=self.device)
        self.model.eval()
        self.model.to(self.device)
        self.initialized = True
        print('✓ Model loaded successfully')
    
    def preprocess_full_bvh_to_body(self, full_bvh_path):
        full_motion = Motion.load_bvh(full_bvh_path)
        body_motion = remove_joints(full_motion, [self.LEFT_HAND_NAME, self.RIGHT_HAND_NAME])
        
        if self.LEFT_HAND_NAME in body_motion.names:
            left_hand_idx = body_motion.names.index(self.LEFT_HAND_NAME)
            body_motion.rotations[:, left_hand_idx, :] = np.array([1.0, 0.0, 0.0, 0.0])
        
        if self.RIGHT_HAND_NAME in body_motion.names:
            right_hand_idx = body_motion.names.index(self.RIGHT_HAND_NAME)
            body_motion.rotations[:, right_hand_idx, :] = np.array([1.0, 0.0, 0.0, 0.0])
        
        return body_motion.rotations, body_motion.positions
    
    def extract_body_features(self, body_rot, body_pos, reference_frame_idx=0):
        num_frames = body_rot.shape[0]
        
        temp_motion = self.body_template.copy()
        temp_motion.rotations = body_rot
        temp_motion.positions = body_pos
        global_positions = temp_motion.global_positions
        
        reference_frame_root_xz = global_positions[reference_frame_idx, 0, [0, 2]]
        global_positions[:, :, [0, 2]] -= reference_frame_root_xz
        
        velocity = np.zeros_like(global_positions)
        velocity[1:] = global_positions[1:] - global_positions[:-1]
        velocity[0] = velocity[1]
        
        global_pos_norm = (global_positions - self.body_pos_mean) / self.body_pos_std
        velocities_norm = (velocity - self.body_vel_mean) / self.body_vel_std
        
        global_pos_norm = torch.from_numpy(global_pos_norm.astype(np.float32))
        velocities_norm = torch.from_numpy(velocities_norm.astype(np.float32))
        local_rot = torch.from_numpy(body_rot.astype(np.float32))
        
        body_motion = torch.cat([global_pos_norm, velocities_norm, local_rot], dim=-1)
        body_motion_flat = body_motion.reshape(num_frames, -1)
        
        return body_motion_flat, global_positions
    
    def generate(self, body_rot, body_pos, body_global_pos_raw, 
                 num_inference_steps=50, guidance_scale=1.0, stride=150, seed=None,
                 progress_callback=None):
        if not self.initialized:
            self.initialize()
        
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        total_frames = body_rot.shape[0]
        body_features, _ = self.extract_body_features(body_rot, body_pos)
        
        num_windows = 0
        temp_idx = 0
        while temp_idx < total_frames:
            num_windows += 1
            if temp_idx + stride >= total_frames:
                break
            temp_idx += stride
        
        all_lh_rotations = []
        all_rh_rotations = []
        past_hand_motion = torch.zeros(1, self.past_frame, 2 * self.hand_feat_dim).to(self.device)
        
        start_idx = 0
        window_idx = 0
        
        with torch.no_grad():
            while start_idx < total_frames:
                if progress_callback:
                    progress_callback(window_idx, num_windows, f"Processing window {window_idx+1}/{num_windows}")
                
                window_idx += 1
                end_idx = min(start_idx + self.window_size, total_frames)
                current_window_size = end_idx - start_idx
                
                if current_window_size < self.window_size:
                    body_window = body_features[start_idx:end_idx]
                    pad_size = self.window_size - current_window_size
                    body_window_padded = torch.cat([
                        body_window,
                        body_window[-1:].repeat(pad_size, 1)
                    ], dim=0)
                    body_window = body_window_padded.unsqueeze(0).to(self.device)
                else:
                    body_window = body_features[start_idx:end_idx].unsqueeze(0).to(self.device)
                
                guidance_tensor = torch.tensor([guidance_scale], device=self.device)
                generated_hand = self.model(
                    body_window,
                    past_hand_motion,
                    guidance_tensor
                )
                
                generated_hand = generated_hand[0].cpu()
                generated_hand = generated_hand[:current_window_size]
                
                lh_flat = generated_hand[:, :self.hand_feat_dim]
                rh_flat = generated_hand[:, self.hand_feat_dim:]
                
                lh_rot_feat = lh_flat.reshape(current_window_size, self.num_hand_joints, self.rot_feat_dim)
                rh_rot_feat = rh_flat.reshape(current_window_size, self.num_hand_joints, self.rot_feat_dim)
                
                if self.rot_req == '6d':
                    lh_rotations = nn_transforms.repr6d2quat(lh_rot_feat).numpy()
                    rh_rotations = nn_transforms.repr6d2quat(rh_rot_feat).numpy()
                elif self.rot_req == 'q':
                    lh_rotations = lh_rot_feat.numpy()
                    rh_rotations = rh_rot_feat.numpy()
                else:
                    raise NotImplementedError(f'rot_req={self.rot_req} not supported')
                
                all_lh_rotations.append(lh_rotations)
                all_rh_rotations.append(rh_rotations)
                
                if current_window_size >= self.past_frame:
                    past_hand_motion = generated_hand[-self.past_frame:].unsqueeze(0).to(self.device)
                else:
                    combined = torch.cat([past_hand_motion[0], generated_hand], dim=0)
                    past_hand_motion = combined[-self.past_frame:].unsqueeze(0).to(self.device)
                
                if start_idx + stride >= total_frames:
                    break
                start_idx += stride
        
        if stride >= self.window_size:
            all_lh_rotations = np.concatenate(all_lh_rotations, axis=0)
            all_rh_rotations = np.concatenate(all_rh_rotations, axis=0)
        else:
            blended_lh = []
            blended_rh = []
            for i, (lh, rh) in enumerate(zip(all_lh_rotations, all_rh_rotations)):
                if i < len(all_lh_rotations) - 1:
                    blended_lh.append(lh[:stride])
                    blended_rh.append(rh[:stride])
                else:
                    blended_lh.append(lh)
                    blended_rh.append(rh)
            all_lh_rotations = np.concatenate(blended_lh, axis=0)
            all_rh_rotations = np.concatenate(blended_rh, axis=0)
        
        all_lh_rotations = clean_quat(all_lh_rotations[:total_frames])
        all_rh_rotations = clean_quat(all_rh_rotations[:total_frames])
        
        if progress_callback:
            progress_callback(num_windows, num_windows, "Post-processing (smoothing)...")
        
        for joint_idx in range(self.num_hand_joints):
            for dim in range(4):
                all_lh_rotations[:, joint_idx, dim] = gaussian_filter1d(all_lh_rotations[:, joint_idx, dim], sigma=1.5)
                all_rh_rotations[:, joint_idx, dim] = gaussian_filter1d(all_rh_rotations[:, joint_idx, dim], sigma=1.5)
        
        if progress_callback:
            progress_callback(num_windows, num_windows, "Generation complete!")
        
        return all_lh_rotations, all_rh_rotations
    
    def export_bvh(self, body_rot, body_pos, body_global_pos, lh_rotations, rh_rotations, output_path):
        num_frames = body_rot.shape[0]
        
        merged = self.full_template.copy()
        merged.rotations = np.zeros((num_frames, self.full_template.joint_num, 4), dtype=np.float32)
        merged.rotations[:, :, 0] = 1.0
        merged.positions = np.zeros((num_frames, self.full_template.joint_num, 3), dtype=np.float32)
        
        body_export_rot = body_rot.copy()
        lh_idx_in_body = self.body_template.names.index(self.LEFT_HAND_NAME) if self.LEFT_HAND_NAME in self.body_template.names else None
        rh_idx_in_body = self.body_template.names.index(self.RIGHT_HAND_NAME) if self.RIGHT_HAND_NAME in self.body_template.names else None
        
        if lh_idx_in_body is not None:
            body_export_rot[:, lh_idx_in_body, :] = np.array([1.0, 0.0, 0.0, 0.0])
        if rh_idx_in_body is not None:
            body_export_rot[:, rh_idx_in_body, :] = np.array([1.0, 0.0, 0.0, 0.0])
        
        body_joint_idx = [self.full_template.names.index(name) for name in self.body_template.names]
        merged.rotations[:, body_joint_idx, :] = body_export_rot
        merged.positions[:, 0, :] = body_global_pos[:, 0, :]
        
        lh_joint_idx = [self.full_template.names.index(name) for name in self.lh_template.names]
        rh_joint_idx = [self.full_template.names.index(name) for name in self.rh_template.names]
        merged.rotations[:, lh_joint_idx, :] = lh_rotations
        merged.rotations[:, rh_joint_idx, :] = rh_rotations
        
        lh_hand_idx = self.full_template.names.index(self.LEFT_HAND_NAME)
        lh_parent_idx = self.full_template.parents[lh_hand_idx]
        parent_global_orient = merged.get_joint_orientation()[:, lh_parent_idx, :]
        hand_global_orient = lh_rotations[:, 0, :]
        
        parent_quat = parent_global_orient[:, [1, 2, 3, 0]]
        hand_quat = hand_global_orient[:, [1, 2, 3, 0]]
        local_rot_lh = R.from_quat(parent_quat).inv() * R.from_quat(hand_quat)
        merged.rotations[:, lh_hand_idx, :] = local_rot_lh.as_quat()[:, [3, 0, 1, 2]]
        
        rh_hand_idx = self.full_template.names.index(self.RIGHT_HAND_NAME)
        rh_parent_idx = self.full_template.parents[rh_hand_idx]
        parent_global_orient = merged.get_joint_orientation()[:, rh_parent_idx, :]
        hand_global_orient = rh_rotations[:, 0, :]
        
        parent_quat = parent_global_orient[:, [1, 2, 3, 0]]
        hand_quat = hand_global_orient[:, [1, 2, 3, 0]]
        local_rot_rh = R.from_quat(parent_quat).inv() * R.from_quat(hand_quat)
        merged.rotations[:, rh_hand_idx, :] = local_rot_rh.as_quat()[:, [3, 0, 1, 2]]
        
        merged.export(output_path)
    
    def process_bvh(self, input_bvh_path, num_inference_steps=50, guidance_scale=1.0, seed=0,
                    progress_callback=None):
        input_path = Path(input_bvh_path)
        output_path = input_path.parent / f"{input_path.stem}_add_hand.bvh"
        
        print(f'Processing: {input_path.name}')
        
        if progress_callback:
            progress_callback(0, 100, "Preprocessing...")
        
        body_rot, body_pos = self.preprocess_full_bvh_to_body(str(input_path))
        _, body_global_pos_raw = self.extract_body_features(body_rot, body_pos)
        
        if progress_callback:
            progress_callback(10, 100, "Generating hand motion...")
        
        lh_rotations, rh_rotations = self.generate(
            body_rot=body_rot,
            body_pos=body_pos,
            body_global_pos_raw=body_global_pos_raw,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            stride=150,
            seed=seed,
            progress_callback=lambda cur, total, msg: progress_callback(
                10 + int(80 * cur / total), 100, msg
            ) if progress_callback else None
        )
        
        if progress_callback:
            progress_callback(90, 100, "Exporting BVH...")
        
        self.export_bvh(
            body_rot=body_rot,
            body_pos=body_pos,
            body_global_pos=body_global_pos_raw,
            lh_rotations=lh_rotations,
            rh_rotations=rh_rotations,
            output_path=str(output_path)
        )
        
        if progress_callback:
            progress_callback(100, 100, "Complete!")
        
        print(f'✓ Saved to: {output_path.name}')
        
        return str(output_path)


def register():
    pass


def unregister():
    pass

