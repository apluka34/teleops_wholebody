#!/usr/bin/env python3
"""
FBX to Unitree G1 Robot Joint Converter - Simple Version

This version focuses on reliable conversion with better error handling.
Includes multiple fallback options when FBX parsing fails.

Requirements:
    pip install numpy pandas

Usage:
    python fbx_to_g1_simple.py input_file.fbx output_file.csv
    python fbx_to_g1_simple.py --demo output_file.csv  # Generate demo data
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import argparse
import logging
import struct
import subprocess
import json

# Unitree G1 Joint Configuration (30 joints)
G1_JOINT_ORDER = [
    # Root joint (7 DOF: position XYZ + quaternion XYZW)
    'root_joint_x', 'root_joint_y', 'root_joint_z',
    'root_joint_qx', 'root_joint_qy', 'root_joint_qz', 'root_joint_qw',
    
    # Left leg (6 DOF)
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
    'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    
    # Right leg (6 DOF)
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
    'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    
    # Waist (3 DOF)
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    
    # Left arm (7 DOF)
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
    
    # Right arm (7 DOF)
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
    'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint'
]

class SimpleG1Converter:
    def __init__(self, target_fps: int = 30):
        self.target_fps = target_fps
        
        # Setup logging
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.logger = logging.getLogger(__name__)
        
    def inspect_fbx_file(self, fbx_path: str) -> Dict:
        """Inspect FBX file structure and extract basic information"""
        info = {
            'is_binary': False,
            'version': None,
            'has_animation': False,
            'file_size': 0
        }
        
        try:
            info['file_size'] = os.path.getsize(fbx_path)
            self.logger.info(f"FBX file size: {info['file_size'] / 1024:.1f} KB")
            
            with open(fbx_path, 'rb') as f:
                # Read first 27 bytes for header
                header = f.read(27)
                
                if header.startswith(b'Kaydara FBX Binary'):
                    info['is_binary'] = True
                    # Read version (bytes 23-27)
                    version_bytes = header[23:27]
                    info['version'] = struct.unpack('<I', version_bytes)[0]
                    self.logger.info(f"Binary FBX detected, version: {info['version']}")
                    
                    # Try to find animation data markers
                    f.seek(0)
                    content = f.read(min(50000, info['file_size']))  # Read first 50KB
                    
                    # Look for common animation-related strings
                    anim_markers = [b'AnimationStack', b'AnimationLayer', b'AnimCurve', 
                                  b'KeyTime', b'KeyValue', b'Takes']
                    for marker in anim_markers:
                        if marker in content:
                            info['has_animation'] = True
                            self.logger.info(f"Found animation marker: {marker.decode()}")
                            break
                            
                else:
                    # Try ASCII FBX
                    f.seek(0)
                    first_line = f.readline(100).decode('utf-8', errors='ignore')
                    if 'FBX' in first_line:
                        self.logger.info("ASCII FBX detected")
                        # Read more to check for animation
                        f.seek(0)
                        content = f.read(min(10000, info['file_size'])).decode('utf-8', errors='ignore')
                        if any(word in content for word in ['AnimationStack', 'KeyTime', 'AnimCurve']):
                            info['has_animation'] = True
                    else:
                        self.logger.warning("File doesn't appear to be a valid FBX file")
                        
        except Exception as e:
            self.logger.error(f"Error inspecting FBX file: {e}")
            
        return info
    
    def generate_realistic_walking_data(self, duration_seconds: float = 3.0) -> np.ndarray:
        """Generate realistic walking animation data for Unitree G1"""
        num_frames = int(duration_seconds * self.target_fps)
        data = np.zeros((num_frames, len(G1_JOINT_ORDER)))
        
        self.logger.info(f"Generating {num_frames} frames of walking animation ({duration_seconds}s)")
        
        for frame in range(num_frames):
            t = frame / self.target_fps  # Time in seconds
            
            # Walking cycle parameters
            step_freq = 1.0  # 1 step per second
            stride_length = 0.5
            step_height = 0.05
            
            # Root position (walking forward with vertical oscillation)
            data[frame, 0] = t * stride_length  # X - forward motion
            data[frame, 1] = 0.95 + step_height * abs(np.sin(t * step_freq * 2 * np.pi))  # Y - height
            data[frame, 2] = 0.02 * np.sin(t * step_freq * 4 * np.pi)  # Z - side sway
            
            # Root orientation (slight body rotation)
            roll = 0.05 * np.sin(t * step_freq * 4 * np.pi)
            pitch = 0.0
            yaw = 0.02 * np.sin(t * step_freq * 2 * np.pi)
            
            # Convert to quaternion (simplified)
            data[frame, 3] = roll * 0.5  # qx
            data[frame, 4] = pitch * 0.5  # qy  
            data[frame, 5] = yaw * 0.5   # qz
            data[frame, 6] = 0.98        # qw
            
            # Left leg (indices 7-12)
            # Hip pitch, roll, yaw, knee, ankle pitch, roll
            phase_left = t * step_freq * 2 * np.pi
            data[frame, 7] = 0.3 * np.sin(phase_left)           # left_hip_pitch
            data[frame, 8] = 0.05 * np.sin(phase_left * 2)      # left_hip_roll
            data[frame, 9] = 0.02 * np.sin(phase_left)          # left_hip_yaw
            data[frame, 10] = max(0, -0.6 * np.sin(phase_left)) # left_knee (always negative)
            data[frame, 11] = 0.2 * np.sin(phase_left)          # left_ankle_pitch
            data[frame, 12] = 0.02 * np.sin(phase_left * 2)     # left_ankle_roll
            
            # Right leg (indices 13-18) - opposite phase
            phase_right = phase_left + np.pi
            data[frame, 13] = 0.3 * np.sin(phase_right)           # right_hip_pitch
            data[frame, 14] = -0.05 * np.sin(phase_right * 2)     # right_hip_roll
            data[frame, 15] = 0.02 * np.sin(phase_right)          # right_hip_yaw
            data[frame, 16] = max(0, -0.6 * np.sin(phase_right))  # right_knee
            data[frame, 17] = 0.2 * np.sin(phase_right)           # right_ankle_pitch
            data[frame, 18] = -0.02 * np.sin(phase_right * 2)     # right_ankle_roll
            
            # Waist (indices 19-21)
            data[frame, 19] = 0.03 * np.sin(t * step_freq * 4 * np.pi)  # waist_yaw
            data[frame, 20] = 0.02 * np.sin(t * step_freq * 4 * np.pi)  # waist_roll
            data[frame, 21] = 0.01 * np.sin(t * step_freq * 2 * np.pi)  # waist_pitch
            
            # Left arm (indices 22-28) - swings opposite to left leg
            arm_phase_left = phase_left + np.pi
            data[frame, 22] = 0.2 * np.sin(arm_phase_left)    # left_shoulder_pitch
            data[frame, 23] = 0.05 * np.sin(arm_phase_left)   # left_shoulder_roll
            data[frame, 24] = 0.02 * np.sin(arm_phase_left)   # left_shoulder_yaw
            data[frame, 25] = 0.1 + 0.05 * np.sin(arm_phase_left)  # left_elbow (always bent)
            data[frame, 26] = 0.01 * np.sin(arm_phase_left * 2)     # left_wrist_roll
            data[frame, 27] = 0.01 * np.sin(arm_phase_left)         # left_wrist_pitch
            data[frame, 28] = 0.005 * np.sin(arm_phase_left)        # left_wrist_yaw
            
            # Right arm (indices 29-35) - swings opposite to right leg  
            arm_phase_right = phase_right + np.pi
            data[frame, 29] = 0.2 * np.sin(arm_phase_right)   # right_shoulder_pitch
            data[frame, 30] = -0.05 * np.sin(arm_phase_right) # right_shoulder_roll
            data[frame, 31] = 0.02 * np.sin(arm_phase_right)  # right_shoulder_yaw
            data[frame, 32] = 0.1 + 0.05 * np.sin(arm_phase_right) # right_elbow
            data[frame, 33] = -0.01 * np.sin(arm_phase_right * 2)   # right_wrist_roll
            data[frame, 34] = 0.01 * np.sin(arm_phase_right)        # right_wrist_pitch
            data[frame, 35] = -0.005 * np.sin(arm_phase_right)      # right_wrist_yaw
            
        return data
    
    def create_standing_pose(self, duration_seconds: float = 1.0) -> np.ndarray:
        """Generate a static standing pose"""
        num_frames = int(duration_seconds * self.target_fps)
        data = np.zeros((num_frames, len(G1_JOINT_ORDER)))
        
        # Set standing pose values
        for frame in range(num_frames):
            # Root position
            data[frame, 0] = 0.0    # x
            data[frame, 1] = 0.95   # y (standing height)
            data[frame, 2] = 0.0    # z
            
            # Root orientation (upright)
            data[frame, 3] = 0.0    # qx
            data[frame, 4] = 0.0    # qy
            data[frame, 5] = 0.0    # qz
            data[frame, 6] = 1.0    # qw
            
            # Slight knee bend for stability
            data[frame, 10] = -0.05  # left_knee
            data[frame, 16] = -0.05  # right_knee
            
            # Arms at sides
            data[frame, 25] = 0.05   # left_elbow slight bend
            data[frame, 32] = 0.05   # right_elbow slight bend
            
        return data
    
    def find_blender_executable(self) -> Optional[str]:
        """Find Blender executable on the system"""
        import shutil
        
        # Common Blender executable names
        blender_names = ['blender', 'blender.exe']
        
        # First try to find in PATH
        for name in blender_names:
            blender_path = shutil.which(name)
            if blender_path:
                self.logger.info(f"Found Blender in PATH: {blender_path}")
                return blender_path
        
        # Common installation paths
        common_paths = [
            # Windows
            r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe", 
            r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 3.6\blender.exe",
            r"C:\Program Files (x86)\Blender Foundation\Blender 4.2\blender.exe",
            r"C:\Program Files (x86)\Blender Foundation\Blender 4.1\blender.exe",
            
            # macOS
            "/Applications/Blender.app/Contents/MacOS/Blender",
            "/Applications/Blender 4.2/Blender.app/Contents/MacOS/Blender",
            "/Applications/Blender 4.1/Blender.app/Contents/MacOS/Blender",
            
            # Linux
            "/usr/bin/blender",
            "/usr/local/bin/blender",
            "/opt/blender/blender",
            "/snap/bin/blender",
            "~/Applications/blender/blender",
        ]
        
        for path in common_paths:
            expanded_path = os.path.expanduser(path)
            if os.path.isfile(expanded_path):
                self.logger.info(f"Found Blender at: {expanded_path}")
                return expanded_path
        
        self.logger.warning("Blender not found in common locations")
        return None
    
    def extract_fbx_with_blender(self, fbx_path: str) -> Optional[Dict]:
        """Use Blender to extract FBX animation data"""
        blender_exe = self.find_blender_executable()
        if not blender_exe:
            self.logger.error("Blender not found on system")
            return None
        
        self.logger.info(f"Using Blender: {blender_exe}")
        
        # Create Blender Python script
        import tempfile
        import json
        
        # Absolute paths for cross-platform compatibility
        fbx_abs_path = os.path.abspath(fbx_path)
        
        blender_script = f'''
import bpy
import json
import sys
import os
import mathutils

print("Starting FBX extraction...")

# Clear existing scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

# Clear existing collections
for collection in bpy.data.collections:
    bpy.data.collections.remove(collection)

print(f"Importing FBX: {fbx_abs_path}")

# Import FBX file
try:
    bpy.ops.import_scene.fbx(filepath=r"{fbx_abs_path}")
    print("✅ FBX imported successfully")
except Exception as e:
    print(f"❌ Error importing FBX: {{e}}")
    sys.exit(1)

# Find armature object
armature = None
for obj in bpy.context.scene.objects:
    if obj.type == 'ARMATURE':
        armature = obj
        print(f"Found armature: {{obj.name}}")
        break

if armature is None:
    print("❌ No armature found in FBX")
    sys.exit(1)

# Check for animation data
if not armature.animation_data or not armature.animation_data.action:
    print("❌ No animation data found")
    sys.exit(1)

action = armature.animation_data.action
print(f"Found animation: {{action.name}}")

# Get frame range
frame_start = int(action.frame_range[0])
frame_end = int(action.frame_range[1])
total_frames = frame_end - frame_start + 1

print(f"Animation frames: {{frame_start}} to {{frame_end}} ({{total_frames}} frames)")

# Set armature as active and go to pose mode
bpy.context.view_layer.objects.active = armature
bpy.ops.object.mode_set(mode='POSE')

# Extract bone data for each frame
animation_data = {{}}

for frame in range(frame_start, frame_end + 1):
    # Set current frame
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    
    frame_data = {{}}
    
    # Extract bone transforms
    for bone in armature.pose.bones:
        bone_name = bone.name.lower()
        
        # Get bone matrix in armature space
        if bone.parent:
            # Relative to parent
            bone_matrix = bone.parent.matrix.inverted() @ bone.matrix
        else:
            # Root bone - use world space
            bone_matrix = armature.matrix_world @ bone.matrix
        
        # Extract components
        translation = bone_matrix.to_translation()
        rotation_euler = bone_matrix.to_euler('XYZ')
        rotation_quat = bone_matrix.to_quaternion()
        scale = bone_matrix.to_scale()
        
        frame_data[bone_name] = {{
            'translation': [float(translation.x), float(translation.y), float(translation.z)],
            'rotation': [float(rotation_euler.x), float(rotation_euler.y), float(rotation_euler.z)],
            'quaternion': [float(rotation_quat.x), float(rotation_quat.y), float(rotation_quat.z), float(rotation_quat.w)],
            'scale': [float(scale.x), float(scale.y), float(scale.z)]
        }}
    
    animation_data[frame - frame_start] = frame_data
    
    if (frame - frame_start) % 10 == 0:
        print(f"Processed frame {{frame - frame_start + 1}}/{{total_frames}}")

# Save animation data to JSON
output_file = r"{fbx_abs_path}.json"
try:
    with open(output_file, 'w') as f:
        json.dump(animation_data, f, indent=2)
    print(f"✅ Animation data saved to: {{output_file}}")
    print(f"📊 Extracted {{len(animation_data)}} frames with {{len(list(animation_data.values())[0])}} bones")
except Exception as e:
    print(f"❌ Error saving data: {{e}}")
    sys.exit(1)
'''

        # Write script to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(blender_script)
            script_path = f.name
        
        try:
            # Run Blender with the script
            self.logger.info("Running Blender to extract FBX data...")
            cmd = [blender_exe, '--background', '--python', script_path]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            # Print Blender output for debugging
            if result.stdout:
                print("Blender output:")
                print(result.stdout)
            if result.stderr:
                print("Blender errors:")
                print(result.stderr)
            
            if result.returncode != 0:
                self.logger.error(f"Blender script failed with return code: {result.returncode}")
                return None
            
            # Load the extracted JSON data
            json_path = f"{fbx_abs_path}.json"
            if os.path.exists(json_path):
                try:
                    with open(json_path, 'r') as f:
                        data = json.load(f)
                    os.remove(json_path)  # Clean up
                    self.logger.info(f"Successfully extracted animation data: {len(data)} frames")
                    return data
                except Exception as e:
                    self.logger.error(f"Error loading extracted data: {e}")
                    return None
            else:
                self.logger.error("No animation data file created by Blender")
                return None
                
        except subprocess.TimeoutExpired:
            self.logger.error("Blender extraction timed out (5 minutes)")
            return None
        except Exception as e:
            self.logger.error(f"Error running Blender: {e}")
            return None
        finally:
            # Clean up script file
            try:
                os.remove(script_path)
            except:
                pass
    
    def convert_fbx_basic(self, fbx_path: str) -> Optional[np.ndarray]:
        """Attempt FBX conversion using Blender"""
        self.logger.info("Attempting FBX parsing with Blender...")
        
        # Inspect the file first
        file_info = self.inspect_fbx_file(fbx_path)
        
        if not file_info['has_animation']:
            self.logger.warning("No animation data detected in FBX file")
            # Still try extraction in case detection was wrong
        
        # Try Blender extraction
        raw_data = self.extract_fbx_with_blender(fbx_path)
        if raw_data is None:
            self.logger.error("Blender extraction failed")
            return None
        
        # Process the extracted data
        return self.process_blender_data(raw_data)
    
    def process_blender_data(self, raw_data: Dict) -> Optional[np.ndarray]:
        """Process raw animation data from Blender into G1 format"""
        if not raw_data:
            return None
        
        num_frames = len(raw_data)
        g1_data = np.zeros((num_frames, len(G1_JOINT_ORDER)))
        
        self.logger.info(f"Processing {num_frames} frames of animation data")
        
        # Print available bones for debugging
        if raw_data:
            first_frame_key = list(raw_data.keys())[0]
            first_frame = raw_data[first_frame_key]
            bone_names = list(first_frame.keys())
            self.logger.info(f"Available bones: {bone_names[:10]}...")  # Show first 10 bones
        
        # Joint mapping from FBX bone names to G1 joints
        bone_to_g1_mapping = {
            'hips': 'root',
            'root': 'root', 
            'pelvis': 'root',
            'mixamorig:hips': 'root',
            'skeleton-phuc': 'root',  # Added based on your bone list
            
            # Left leg
            'leftupleg': 'left_hip',
            'mixamorig:leftupleg': 'left_hip',
            'lthigh': 'left_hip',  # Added from your bone list
            'leftleg': 'left_knee', 
            'mixamorig:leftleg': 'left_knee',
            'lshin': 'left_knee',  # Added from your bone list
            'leftfoot': 'left_ankle',
            'mixamorig:leftfoot': 'left_ankle',
            'lfoot': 'left_ankle',  # Added from your bone list
            
            # Right leg
            'rightupleg': 'right_hip',
            'mixamorig:rightupleg': 'right_hip',
            'rthigh': 'right_hip',  # Added from your bone list
            'rightleg': 'right_knee',
            'mixamorig:rightleg': 'right_knee',
            'rshin': 'right_knee',  # Added from your bone list
            'rightfoot': 'right_ankle',
            'mixamorig:rightfoot': 'right_ankle',
            'rfoot': 'right_ankle',  # Added from your bone list
            
            # Spine/Waist
            'spine': 'waist',
            'spine1': 'waist',
            'mixamorig:spine': 'waist',
            'mixamorig:spine1': 'waist',
            'chest': 'waist',  # Added from your bone list
            'abdomen': 'waist',  # Added from your bone list
            
            # Left arm
            'leftshoulder': 'left_shoulder',
            'mixamorig:leftshoulder': 'left_shoulder',
            'lshoulder': 'left_shoulder',  # Added from your bone list
            'leftarm': 'left_elbow',
            'mixamorig:leftarm': 'left_elbow',
            'luarm': 'left_elbow',  # Added from your bone list
            'lfarm': 'left_elbow',  # Added from your bone list
            'leftforearm': 'left_elbow',
            'mixamorig:leftforearm': 'left_elbow', 
            'lefthand': 'left_wrist',
            'mixamorig:lefthand': 'left_wrist',
            'lhand': 'left_wrist',  # Added from your bone list
            
            # Right arm
            'rightshoulder': 'right_shoulder',
            'mixamorig:rightshoulder': 'right_shoulder',
            'rshoulder': 'right_shoulder',  # Added from your bone list
            'rightarm': 'right_elbow',
            'mixamorig:rightarm': 'right_elbow',
            'ruarm': 'right_elbow',  # Added from your bone list
            'rfarm': 'right_elbow',  # Added from your bone list
            'rightforearm': 'right_elbow',
            'mixamorig:rightforearm': 'right_elbow',
            'righthand': 'right_wrist', 
            'mixamorig:righthand': 'right_wrist',
            'rhand': 'right_wrist',  # Added from your bone list
        }
        
        # Process each frame
        for frame_idx_key in raw_data.keys():
            frame_idx = int(frame_idx_key) if isinstance(frame_idx_key, str) else frame_idx_key
            
            # Skip if frame index is out of bounds
            if frame_idx >= num_frames:
                continue
                
            frame_data = raw_data[frame_idx_key]
            
            # Process each G1 joint
            for g1_idx, g1_joint in enumerate(G1_JOINT_ORDER):
                
                if 'root_joint' in g1_joint:
                    # Handle root joint (position + quaternion)
                    root_bone_data = None
                    # Try different possible root bone names
                    for bone_name in ['hips', 'root', 'pelvis', 'mixamorig:hips', 'skeleton-phuc']:
                        if bone_name in frame_data:
                            root_bone_data = frame_data[bone_name]
                            break
                    
                    if root_bone_data:
                        try:
                            if g1_joint == 'root_joint_x':
                                # Convert from millimeters to meters
                                g1_data[frame_idx, g1_idx] = root_bone_data['translation'][0] / 1000.0
                            elif g1_joint == 'root_joint_y':
                                # Convert from millimeters to meters
                                g1_data[frame_idx, g1_idx] = root_bone_data['translation'][1] / 1000.0
                            elif g1_joint == 'root_joint_z':
                                # Convert from millimeters to meters
                                g1_data[frame_idx, g1_idx] = root_bone_data['translation'][2] / 1000.0
                            elif g1_joint == 'root_joint_qx':
                                g1_data[frame_idx, g1_idx] = root_bone_data['quaternion'][0]
                            elif g1_joint == 'root_joint_qy':
                                g1_data[frame_idx, g1_idx] = root_bone_data['quaternion'][1]
                            elif g1_joint == 'root_joint_qz':
                                g1_data[frame_idx, g1_idx] = root_bone_data['quaternion'][2]
                            elif g1_joint == 'root_joint_qw':
                                g1_data[frame_idx, g1_idx] = root_bone_data['quaternion'][3]
                        except (KeyError, IndexError) as e:
                            # Use default values if data is missing
                            if 'root_joint_y' in g1_joint:
                                g1_data[frame_idx, g1_idx] = 0.95  # Default standing height in meters
                            elif 'root_joint_qw' in g1_joint:
                                g1_data[frame_idx, g1_idx] = 1.0   # Default quaternion W
                            else:
                                g1_data[frame_idx, g1_idx] = 0.0
                
                else:
                    # Handle regular joints (single rotation value)
                    joint_base = g1_joint.replace('_joint', '')
                    joint_group = joint_base.replace('_pitch', '').replace('_roll', '').replace('_yaw', '')
                    
                    # Find corresponding bone data
                    bone_data = None
                    matched_bone = None
                    for bone_name, g1_name in bone_to_g1_mapping.items():
                        if g1_name == joint_group and bone_name in frame_data:
                            bone_data = frame_data[bone_name]
                            matched_bone = bone_name
                            break
                    
                    if bone_data:
                        try:
                            # Extract rotation component based on axis
                            if '_pitch' in g1_joint:
                                g1_data[frame_idx, g1_idx] = bone_data['rotation'][0]  # X-axis
                            elif '_yaw' in g1_joint:
                                g1_data[frame_idx, g1_idx] = bone_data['rotation'][1]  # Y-axis  
                            elif '_roll' in g1_joint:
                                g1_data[frame_idx, g1_idx] = bone_data['rotation'][2]  # Z-axis
                        except (KeyError, IndexError):
                            # Use default value if rotation data is missing
                            g1_data[frame_idx, g1_idx] = 0.0
        
        # Log mapping success
        mapped_joints = 0
        for g1_joint in G1_JOINT_ORDER:
            if not 'root_joint' in g1_joint:
                joint_group = g1_joint.replace('_joint', '').replace('_pitch', '').replace('_roll', '').replace('_yaw', '')
                for bone_name, g1_name in bone_to_g1_mapping.items():
                    if g1_name == joint_group:
                        # Check if this bone exists in the data
                        first_frame_key = list(raw_data.keys())[0]
                        if bone_name in raw_data[first_frame_key]:
                            mapped_joints += 1
                            break
        
        self.logger.info(f"Successfully mapped {mapped_joints} joints out of {len(G1_JOINT_ORDER)} G1 joints")
        self.logger.info("Successfully processed animation data to G1 format")
        self.logger.info("✅ Unit conversion: FBX translation (mm) → G1 position (m)")
        return g1_data
    
    def save_to_csv(self, data: np.ndarray, output_path: str):
        """Save data to CSV file (no headers, no timestamps)"""
        try:
            # Create DataFrame and save without headers
            df = pd.DataFrame(data)
            df.to_csv(output_path, index=False, header=False, float_format='%.6f')
            
            self.logger.info(f"Successfully saved G1 data to: {output_path}")
            print(f"\n✅ Conversion complete!")
            print(f"📁 Output file: {output_path}")
            print(f"📊 Data shape: {data.shape[0]} frames × {data.shape[1]} joints")
            print(f"⏱️  Duration: {data.shape[0] / self.target_fps:.2f} seconds at {self.target_fps} FPS")
            print(f"📝 Format: Raw joint values (no headers, no timestamps)")
            
            # Show sample of first few rows
            print(f"\n📋 Sample data (first 3 frames):")
            for i in range(min(3, data.shape[0])):
                values_str = ','.join([f"{val:.3f}" for val in data[i, :8]])  # First 8 values
                print(f"Frame {i}: {values_str}...")
                
        except Exception as e:
            self.logger.error(f"Error saving CSV file: {e}")
    
    def convert(self, input_fbx: str, output_csv: str, demo_mode: bool = False) -> bool:
        """Main conversion function"""
        print(f"🤖 FBX to Unitree G1 Converter - Simple Version")
        print(f"📥 Input:  {input_fbx}")
        print(f"📤 Output: {output_csv}")
        print(f"🎯 Target: {self.target_fps} FPS, {len(G1_JOINT_ORDER)} joints\n")
        
        if demo_mode:
            self.logger.info("Demo mode: generating sample walking animation")
            g1_data = self.generate_realistic_walking_data(3.0)
        else:
            # Check if input file exists
            if not os.path.exists(input_fbx):
                self.logger.error(f"Input file not found: {input_fbx}")
                return False
            
            # Try to convert FBX
            g1_data = self.convert_fbx_basic(input_fbx)
            
            # Exit if FBX parsing fails - no fallback
            if g1_data is None:
                self.logger.error("FBX conversion failed - no animation data could be extracted")
                self.logger.error("Please ensure your FBX file contains valid animation data")
                return False
        
        if g1_data is None:
            self.logger.error("No data generated")
            return False
        
        # Save to CSV
        self.save_to_csv(g1_data, output_csv)
        return True

def main():
    parser = argparse.ArgumentParser(description='Convert FBX animation to Unitree G1 format - Simple Version')
    parser.add_argument('input_fbx', help='Input FBX file path (or any name for demo mode)')
    parser.add_argument('output_csv', help='Output CSV file path', nargs='?', default=None)
    parser.add_argument('--demo', action='store_true', help='Generate demo walking animation (ignore input file)')
    parser.add_argument('--fps', type=int, default=30, help='Target frame rate (default: 30)')
    parser.add_argument('--duration', type=float, default=3.0, help='Animation duration in seconds (default: 3.0)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Generate output filename if not provided
    if args.output_csv is None:
        if args.demo:
            args.output_csv = "demo_walking_G1.csv"
        else:
            base_name = os.path.splitext(os.path.basename(args.input_fbx))[0]
            args.output_csv = f"{base_name}_G1.csv"
    
    # Create converter
    converter = SimpleG1Converter(target_fps=args.fps)
    
    # Override duration if specified
    if hasattr(args, 'duration') and args.duration != 3.0:
        converter.generate_realistic_walking_data = lambda dur=args.duration: converter.generate_realistic_walking_data(dur)
    
    try:
        success = converter.convert(args.input_fbx, args.output_csv, demo_mode=args.demo)
        
        if success:
            print(f"\n🎉 Success! Your G1 animation data is ready.")
            print(f"💡 Tip: You can now load '{args.output_csv}' into your robot control system")
        
        sys.exit(0 if success else 1)
        
    except KeyboardInterrupt:
        print("\n❌ Conversion cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        logging.exception("Full error details:")
        sys.exit(1)

if __name__ == "__main__":
    main()