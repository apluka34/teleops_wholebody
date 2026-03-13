import torch
import smplx
import numpy as np
import trimesh

# 1. Load Model SMPL-X (Cần đường dẫn tới thư mục chứa file model .pkl gốc, ko phải file data của bạn)
# Tải model gốc tại: https://smpl-x.is.tue.mpg.de/
model_folder = '/home/chuongnl2/workspace/GMR/data/model_smplx/models' 
model = smplx.create(model_folder, model_type='smplx', gender='neutral')

# 2. (Tùy chọn) Load data pkl của bạn vào model
# data_path = 'your_data.pkl'
# ... code load data ...
# model_output = model(body_pose=..., global_orient=...)

# Nếu không load data, mặc định là Zero Pose (T-pose), rất dễ để nhìn trục gốc
output = model(return_full_pose=True)

# 3. Lấy Global Rotation Matrix của các khớp (24 khớp chính)
# Dạng: (Batch, Joints, 3, 3) -> Lấy batch 0
# Đây là Rotation của khớp so với World
# print(output)
joint_transforms = output['joints'].detach().cpu().numpy() 
print(joint_transforms.shape)
joint_names = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", 
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", 
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder", 
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw", "left_eye_smplhf", "right_eye_smplhf"
] 
# (Lưu ý: Tên khớp có thể khác nhau tùy phiên bản smplx/smpl)

# 4. In ra hướng của các trục Local so với World tại T-Pose
print(f"{'Joint':<15} | {'X-Axis (Red)':<20} | {'Y-Axis (Green)':<20} | {'Z-Axis (Blue)':<20}")
print("-" * 85)

for i, name in enumerate(joint_names):
    if i >= len(joint_transforms): break
    
    # Rotation Matrix R: Cột 0 là trục X, Cột 1 là trục Y, Cột 2 là trục Z
    rot_mat = joint_transforms[i][:3, :3]
    
    x_axis = rot_mat[:, 0]
    y_axis = rot_mat[:, 1]
    z_axis = rot_mat[:, 2]
    
    # Làm tròn để dễ nhìn
    x_str = str(np.round(x_axis, 1))
    y_str = str(np.round(y_axis, 1))
    z_str = str(np.round(z_axis, 1))
    
    print(f"{name:<15} | {x_str:<20} | {y_str:<20} | {z_str:<20}")

# Mẹo đọc kết quả:
# Nếu left_knee có X-Axis = [0, 1, 0] -> Trục X của đầu gối đang hướng lên trên (theo World Y)
# Nếu left_knee có X-Axis = [1, 0, 0] -> Trục X của đầu gối đang hướng sang ngang (theo World X)