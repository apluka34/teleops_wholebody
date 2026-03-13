import argparse
import pathlib
import os
import time

import numpy as np
import torch
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import load_gvhmr_pred_file, get_gvhmr_data_offline_fast
from pathlib import Path
from rich import print


def save_smplx_required_npz(
    out_path: str,
    smplx_data: dict,
    gender: str = "neutral",
    surface_model_type: str = "smplx",
    markers_latent=None,
    latent_labels=None,
    markers_latent_vids=None,
):
    """
    Save SMPL-X data to NPZ with required keys.

    Expected in smplx_data:
      - pose_body: (T, 63) axis-angle
      - root_orient: (T, 3) axis-angle
      - trans: (T, 3)
      - betas: (num_betas,) or (1, num_betas)
      - mocap_frame_rate: scalar or 0-d tensor/int
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pose_body = np.asarray(smplx_data["pose_body"])      # (T, 63)
    root_orient = np.asarray(smplx_data["root_orient"])  # (T, 3)
    trans = np.asarray(smplx_data["trans"])              # (T, 3)

    # betas -> (num_betas,)
    betas = np.asarray(smplx_data["betas"])
    if betas.ndim == 2 and betas.shape[0] == 1:
        betas = betas[0]
    betas = betas.astype(np.float32)

    num_betas = int(betas.shape[0])

    # frame rate
    mocap_frame_rate = smplx_data.get("mocap_frame_rate", 30)
    if hasattr(mocap_frame_rate, "item"):  # torch scalar / numpy scalar
        mocap_frame_rate = int(mocap_frame_rate.item())
    else:
        mocap_frame_rate = int(mocap_frame_rate)

    T = int(pose_body.shape[0])
    mocap_time_length = float(T) / float(mocap_frame_rate)

    # SMPL-X extra poses you requested but GVHMR doesn't provide -> zeros
    pose_hand = np.zeros((T, 90), dtype=np.float32)  # left(45)+right(45)
    pose_jaw  = np.zeros((T, 3), dtype=np.float32)
    pose_eye  = np.zeros((T, 6), dtype=np.float32)  # leye(3)+reye(3)

    # A convenient "poses" field (common convention):
    # poses = [root_orient(3), pose_body(63), pose_hand(90), pose_jaw(3), pose_eye(6)] => (T, 165)
    poses = np.concatenate([root_orient, pose_body, pose_hand, pose_jaw, pose_eye], axis=1).astype(np.float32)

    # "trans" and "root_orient"/"pose_body" fields as requested
    trans = trans.astype(np.float32)
    root_orient = root_orient.astype(np.float32)
    pose_body = pose_body.astype(np.float32)

    # Latent/marker fields: keep keys present even if you don't have them
    def _empty(default_shape=(0,)):
        return np.zeros(default_shape, dtype=np.float32)

    markers_latent = _empty() if markers_latent is None else np.asarray(markers_latent)
    latent_labels = np.zeros((0,), dtype=np.int32) if latent_labels is None else np.asarray(latent_labels)
    markers_latent_vids = np.zeros((0,), dtype=np.int32) if markers_latent_vids is None else np.asarray(markers_latent_vids)

    np.savez(
        out_path,

        gender=np.array(gender),
        surface_model_type=np.array(surface_model_type),

        mocap_frame_rate=np.array(mocap_frame_rate, dtype=np.int32),
        mocap_time_length=np.array(mocap_time_length, dtype=np.float32),

        markers_latent=markers_latent,
        latent_labels=latent_labels,
        markers_latent_vids=markers_latent_vids,

        trans=trans,                  # (T, 3)
        poses=poses,                  # (T, 165)
        betas=betas,                  # (num_betas,)
        num_betas=np.array(num_betas, dtype=np.int32),

        root_orient=root_orient,      # (T, 3)
        pose_body=pose_body,          # (T, 63)
        pose_hand=pose_hand,          # (T, 90)
        pose_jaw=pose_jaw,            # (T, 3)
        pose_eye=pose_eye,            # (T, 6)
    )

    print(f"[SMPL-X] Saved required NPZ to: {out_path}")
    return str(out_path)

def align_frames_by_pseudo_ground_dict(
    frames,
    *,
    foot_names=("left_ankle", "right_ankle", "left_foot", "right_foot"),
    up_axis=1,     # 1 nếu Y-up; 2 nếu Z-up
    degree=1,      # polyfit degree
):
    """
    frames: list[dict]
      mỗi frame: { joint_name: (pos_xyz (3,), quat (4,)) , ... }
      pos/quats thường là numpy array
    Trả về list[dict] mới (không sửa in-place).
    """
    L = len(frames)
    if L == 0:
        return frames

    foot_h = np.zeros(L, dtype=np.float64)
    for i, f in enumerate(frames):
        hs = []
        for name in foot_names:
            if name not in f:
                continue
            pos = np.asarray(f[name][0], dtype=np.float64)  # (3,)
            hs.append(pos[up_axis])
        if len(hs) == 0:
            raise KeyError(f"No foot joints found in frame {i}. Missing: {foot_names}")
        foot_h[i] = np.min(hs)

    t = np.arange(L, dtype=np.float64)
    coeff = np.polyfit(t, foot_h, deg=degree)
    fitted = np.poly1d(coeff)(t)  # (L,)

    out = []
    for i, f in enumerate(frames):
        g = float(fitted[i])
        f2 = {}
        for name, (pos, quat) in f.items():
            pos = np.asarray(pos, dtype=np.float64).copy()
            pos[up_axis] -= g + 0.02
            if pos[up_axis] < 0:
                pos[up_axis] = 0.01

            f2[name] = (pos.astype(np.float32), np.asarray(quat, dtype=np.float32))
        out.append(f2)

    return out

if __name__ == "__main__":
    
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gvhmr_pred_file",
        help="SMPLX motion file to load.",
        type=str,
        # required=True,
        default="/home/yanjieze/projects/g1_wbc/GMR/GVHMR/outputs/demo/tennis/hmr4d_results.pt",
    )
    
    parser.add_argument(
        "--robot",
        choices=["m2_v2_toe","m2_v2_27dof", "unitree_g1", "unitree_g1_with_hands", "unitree_h1", "unitree_h1_2",
                 "booster_t1", "booster_t1_29dof","stanford_toddy", "fourier_n1", 
                "engineai_pm01", "kuavo_s45", "hightorque_hi", "galaxea_r1pro", "berkeley_humanoid_lite", "booster_k1",
                "pnd_adam_lite", "openloong", "tienkung"],
        default="unitree_g1",
    )
    
    parser.add_argument(
        "--save_path",
        default=None,
        help="Path to save the robot motion.",
    )
    
    parser.add_argument(
        "--loop",
        default=True,
        action="store_true",
        help="Loop the motion.",
    )

    parser.add_argument(
        "--record_video",
        default=False,
        action="store_true",
        help="Record the video.",
    )

    parser.add_argument(
        "--rate_limit",
        default=False,
        action="store_true",
        help="Limit the rate of the retargeted robot motion to keep the same as the human motion.",
    )

    args = parser.parse_args()


    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"
    
    
    # Load SMPLX trajectory
    smplx_data, body_model, smplx_output, actual_human_height = load_gvhmr_pred_file(
        args.gvhmr_pred_file, SMPLX_FOLDER
    )
    
    # align fps
    tgt_fps = 30
    smplx_data_frames, aligned_fps = get_gvhmr_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=tgt_fps)
    
    smplx_data_frames = align_frames_by_pseudo_ground_dict(
        smplx_data_frames,
        foot_names=("left_ankle","right_ankle","left_foot","right_foot"),
        up_axis=2,   
        degree=1
    )
    # save_smplx_required_npz(
    #     "/home/vm-tuyenlp-desktop/chuongnl2/test_data/gvhmr_smplx_required.npz",
    #     smplx_data_frames,
    #     gender="neutral",
    #     surface_model_type="smplx",
    # )
    # Initialize the retargeting system
    retarget = GMR(
        actual_human_height=actual_human_height,
        src_human="smplx",
        tgt_robot=args.robot,
    )
    
    robot_motion_viewer = RobotMotionViewer(robot_type=args.robot,
                                            motion_fps=aligned_fps,
                                            transparent_robot=0,
                                            record_video=args.record_video,
                                            video_path=f"videos/{args.robot}_{args.gvhmr_pred_file.split('/')[-1].split('.')[0]}.mp4",)
    
    curr_frame = 0
    # FPS measurement variables
    fps_counter = 0
    fps_start_time = time.time()
    fps_display_interval = 2.0  # Display FPS every 2 seconds
    
    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:  # Only create directory if it's not empty
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []
    
    # Start the viewer
    i = 0

    while True:
        if args.loop:
            i = (i + 1) % len(smplx_data_frames)
        else:
            i += 1
            if i >= len(smplx_data_frames):
                break
        
        # FPS measurement
        fps_counter += 1
        current_time = time.time()
        if current_time - fps_start_time >= fps_display_interval:
            actual_fps = fps_counter / (current_time - fps_start_time)
            print(f"Actual rendering FPS: {actual_fps:.2f}")
            fps_counter = 0
            fps_start_time = current_time
        
        # Update task targets.
        smplx_data = smplx_data_frames[i]

        # retarget
        qpos = retarget.retarget(smplx_data)

        # visualize
        robot_motion_viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            human_motion_data=retarget.scaled_human_data,
            # human_motion_data=smplx_data,
            human_pos_offset=np.array([0.0, 0.0, 0.0]),
            show_human_body_name=False,
            rate_limit=args.rate_limit,
        )
        if args.save_path is not None:
            qpos_list.append(qpos)
            
    if args.save_path is not None:
        import pickle
        root_pos = np.array([qpos[:3] for qpos in qpos_list])
        # save from wxyz to xyzw
        root_rot = np.array([qpos[3:7][[1,2,3,0]] for qpos in qpos_list])
        dof_pos = np.array([qpos[7:] for qpos in qpos_list])
        local_body_pos = None
        body_names = None
        
        motion_data = {
            "fps": aligned_fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_body_pos": local_body_pos,
            "link_body_list": body_names,
        }
        with open(args.save_path, "wb") as f:
            pickle.dump(motion_data, f)
        print(f"Saved to {args.save_path}")
            
      
    
    robot_motion_viewer.close()
