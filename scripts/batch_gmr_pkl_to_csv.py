import argparse
import pickle
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert GMR pickle files to CSV (for beyondmimic)")
    parser.add_argument(
        "--folder", type=str, required=True,
        help="Path to the folder containing pickle files from GMR",
    )
    args = parser.parse_args()

    root = Path(args.folder)
    out_root = root / "csv"
    out_root.mkdir(parents=True, exist_ok=True)

    pkl_files = sorted(root.rglob("*.pkl"))
    total = len(pkl_files)

    for i, file_path in enumerate(pkl_files, start=1):
        with file_path.open("rb") as f:
            motion_data = pickle.load(f)

        dof_pos = np.asarray(motion_data["dof_pos"])
        print(dof_pos.shape[1])
        frame_rate = float(motion_data["fps"])

        motion = np.zeros((dof_pos.shape[0], dof_pos.shape[1] + 7), dtype=np.float32)
        motion[:, :3] = np.asarray(motion_data["root_pos"], dtype=np.float32)
        motion[:, 3:7] = np.asarray(motion_data["root_rot"], dtype=np.float32)
        motion[:, 7:] = dof_pos.astype(np.float32)

        if frame_rate > 30.0:
            # downsample to ~30 fps (safe indices)
            step = frame_rate / 30.0
            n = motion.shape[0]
            idx = np.floor(np.arange(0, n, step)).astype(np.int64)
            idx = np.unique(np.clip(idx, 0, n - 1))
            old_length = n
            motion = motion[idx]
            print(f"Downsampled {file_path.name}: {old_length} -> {motion.shape[0]} frames (fps {frame_rate} -> ~30)")

        # output path: keep relative subfolders under csv/
        rel = file_path.relative_to(root).with_suffix(".csv")
        out_path = out_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        np.savetxt(out_path, motion, delimiter=",")
        print(f"({i}/{total}) Saved to {out_path}")
