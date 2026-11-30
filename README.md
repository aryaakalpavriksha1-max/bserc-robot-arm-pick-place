# Autonomous Pick-and-Place with a 4-DOF Robot Arm

**BSERC Def-Space Autumn Internship 2026 – Robotics (Robotic Manipulator Simulation Project)**

A 4-DOF articulated arm that autonomously picks two boxes from a table and places them on a pallet. The arm is modelled with a Denavit–Hartenberg table and a matching URDF. A closed-form inverse kinematics solver drives it, and the motion is planned with cubic trajectories that keep velocity smooth.

![Simulation frame](media/video_frame.png)

▶ **Simulation video (60 s):** [`media/pick_and_place_simulation.mp4`](media/pick_and_place_simulation.mp4)
📄 **Full report:** [`docs/Robotics_Report.pdf`](docs/Robotics_Report.pdf)

## Results

| Metric (from the brief) | Target | Achieved |
|---|---|---|
| End-effector error | < 1 mm | ~2 × 10⁻¹³ mm (5000 random targets + full path) |
| Velocity profiles | Smooth, no jitter | Continuous; every segment starts and ends at rest |
| Autonomy | Start → end, no input | 19 planned segments, 60 s |
| Joint limits | Respected | Yes, at every sample |
| Clearance | No collisions | Carried box ≥ 0.20 m above the table during transfers |

## Robot model

| i | θᵢ | dᵢ [m] | aᵢ [m] | αᵢ | Limits |
|---|---|---|---|---|---|
| 1 | q1 base yaw | 0.30 | 0 | 90° | ±170° |
| 2 | q2 shoulder | 0 | 0.35 | 0 | −10° to 130° |
| 3 | q3 elbow | 0 | 0.30 | 0 | −160° to 0° |
| 4 | q4 wrist pitch | 0 | 0.12 | 0 | ±150° |

The wrist keeps the gripper vertical, so `q2 + q3 + q4 = −90°` at every instant. `arm4dof.urdf` holds the same geometry, with visual, collision and inertial data, and loads in ROS 2 (RViz/Gazebo) or MATLAB `importrobot`.

## How it works

1. **Inverse kinematics (closed form):** wrist centre → base yaw `atan2(y, x)` → planar 2-link solution (elbow up) → wrist angle.
2. **Trajectory:** cubic time scaling `s(τ) = 3τ² − 2τ³`.
   - Joint-space moves for transfers.
   - Straight-line Cartesian moves for approach and lift, with IK solved at every step.
3. **Task:** home → pick A → pallet → pick B → pallet → home, with gripper open/close steps.

![Joint profiles](media/joint_profiles.png)

## Run it

```bash
pip install -r requirements.txt
python test_kinematics.py   # FK/IK accuracy tests and the URDF vs DH check
python analyse.py           # runs the task, prints verification, saves plots + trajectory.csv
python render_video.py      # renders the 60 s MP4 (needs ffmpeg)
```

## Files

| File | Purpose |
|---|---|
| `arm4dof.urdf` | Robot model (links, joints, limits, collision shapes) |
| `robot.py` | DH table, forward kinematics, analytical inverse kinematics |
| `test_kinematics.py` | Accuracy tests (< 1 mm) and URDF vs DH cross-check |
| `trajectory.py` | Autonomous pick-and-place planner with cubic time scaling |
| `analyse.py` | Verification summary and trajectory plots |
| `render_video.py` | 3D animation and video export |
| `trajectory.csv` | Joint trajectory at 200 Hz (can be replayed in ROS 2 or MATLAB) |
| `docs/Robotics_Report.pdf` | Project report |

## Author
Aryaa – B.Tech Aerospace Engineering, IIT Kanpur
