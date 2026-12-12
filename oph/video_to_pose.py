"""
Step 2: Turn the dance video into human poses.

For every video frame, MediaPipe Pose finds 33 body landmarks.
We keep the 3D "world landmarks" (meters, origin = middle of the hips)
and save them as one array of shape (T, 33, 3).

Run:  .venv/bin/python video_to_pose.py [--video data/dancevideo.mp4] [--tag _14s]
Out:  poses/dance_pose.npz   (the numbers, for Step 3)
      poses/pose_check.mp4   (video with skeleton drawn, to check by eye)

Other files use:  from video_to_pose import extract_poses
"""
import os
import numpy as np

from oph_paths import DEFAULT_VIDEO

# Landmark numbers we care about (MediaPipe has 33 in total).
# Full list: 11/12 shoulders, 13/14 elbows, 15/16 wrists,
#            23/24 hips, 25/26 knees, 27/28 ankles   (left/right)
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_ANKLE, R_ANKLE = 27, 28


def extract_poses(video, pose_out, check_out, progress=None, model_complexity=2, log=print):
    """Run MediaPipe Pose on every frame of `video`.
    Writes pose_out (.npz: video, poses (T,33,3), visibility (T,33), fps) and check_out (H.264 skeleton overlay).
    progress(done_frames, total_frames) is called every frame if given. Returns a dict of sanity statistics."""
    import cv2
    import mediapipe as mp
    from video_utils import to_h264

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    for p in (pose_out, check_out):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log(f"Video: {n_frames} frames, {fps:.0f} fps, {w}x{h}")

    # Check video at half size (smaller file).
    writer = cv2.VideoWriter(check_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w // 2, h // 2))

    all_poses = []      # one (33, 3) array per frame
    visibility = []     # one (33,) array per frame: how sure MediaPipe is (0..1)
    missed = 0          # frames where no person was found

    with mp_pose.Pose(model_complexity=model_complexity,   # 2 = most accurate (slowest)
                      smooth_landmarks=True,               # reduce jitter between frames
                      min_detection_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break                                         # end of video
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      # OpenCV = BGR, MediaPipe wants RGB
            result = pose.process(rgb)

            if result.pose_world_landmarks is not None:
                lms = result.pose_world_landmarks.landmark    # 33 landmarks, each has .x .y .z .visibility
                xyz = np.array([[lm.x, lm.y, lm.z] for lm in lms])
                vis = np.array([lm.visibility for lm in lms])
                mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            else:
                missed += 1
                # MediaPipe found nobody in this frame. We still need ONE pose per frame, or the timing breaks.
                # Copy the previous frame's pose (zeros + visibility 0 on the very first frame).
                if all_poses:
                    xyz, vis = all_poses[-1].copy(), visibility[-1].copy()
                else:
                    xyz, vis = np.zeros((33, 3)), np.zeros(33)

            all_poses.append(xyz)
            visibility.append(vis)
            writer.write(cv2.resize(frame, (w // 2, h // 2)))
            if progress is not None:
                progress(len(all_poses), n_frames)

    cap.release()
    writer.release()
    if not all_poses:
        raise RuntimeError(f"no frames could be read from {video}")
    to_h264(check_out)   # make it playable in any player/browser

    poses = np.stack(all_poses)          # (T, 33, 3)
    visibility = np.stack(visibility)    # (T, 33)
    np.savez(pose_out, video=video, poses=poses, visibility=visibility, fps=fps)

    # Sanity checks: do the numbers look like a real human body?
    shoulder_w = np.linalg.norm(poses[:, L_SHOULDER] - poses[:, R_SHOULDER], axis=1)
    hip_w = np.linalg.norm(poses[:, L_HIP] - poses[:, R_HIP], axis=1)
    mid_sh = (poses[:, L_SHOULDER] + poses[:, R_SHOULDER]) / 2
    mid_ank = (poses[:, L_ANKLE] + poses[:, R_ANKLE]) / 2
    height = np.abs(mid_ank[:, 1] - mid_sh[:, 1])     # y axis points DOWN in MediaPipe
    stats = dict(frames=int(len(poses)), fps=float(fps), missed_frames=int(missed),
                 shoulder_width_m=float(np.median(shoulder_w)), hip_width_m=float(np.median(hip_w)),
                 shoulder_to_ankle_m=float(np.median(height)), mean_visibility=float(visibility.mean()))
    log(f"Saved poses shape: {poses.shape}   (frames, landmarks, xyz)")
    log(f"Frames with no person found: {missed}")
    log(f"Shoulder width  (median): {stats['shoulder_width_m']:.2f} m   (real adult ~0.35-0.45)")
    log(f"Hip width       (median): {stats['hip_width_m']:.2f} m   (real adult ~0.20-0.35)")
    log(f"Shoulder-to-ankle height: {stats['shoulder_to_ankle_m']:.2f} m   (real adult ~1.2-1.5)")
    log(f"Average visibility:       {stats['mean_visibility']:.2f}      (1.0 = very sure)")
    return stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="MediaPipe Pose: video -> poses/dance_pose<tag>.npz + check video")
    ap.add_argument("--video", default=DEFAULT_VIDEO, help="dancer video (default $OPH_VIDEO or data/dancevideo.mp4)")
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. _14s -> poses/dance_pose_14s.npz")
    ap.add_argument("--out-dir", default="poses", help="output folder (default poses/)")
    args = ap.parse_args()
    extract_poses(args.video, os.path.join(args.out_dir, f"dance_pose{args.tag}.npz"),
                  os.path.join(args.out_dir, f"pose_check{args.tag}.mp4"))
