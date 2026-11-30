"""
analyse.py - run the autonomous task, verify it, and plot the trajectory profiles.
Outputs: trajectory.csv, figures/*.png, printed verification summary.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import robot as R
from trajectory import Plan, PICKS, PLACES, BOX, PALLET_H

os.makedirs("figures", exist_ok=True)
plan = Plan()
dt = 0.005                                      # 200 Hz sampling
t = np.arange(0.0, plan.T + dt / 2, dt)
Q = np.array([plan.state(ti)[0] for ti in t])
P = np.array([R.fk(q) for q in Q])
Qd = np.gradient(Q, dt, axis=0)                 # joint velocities
Qdd = np.gradient(Qd, dt, axis=0)               # joint accelerations
V = np.linalg.norm(np.gradient(P, dt, axis=0), axis=1)   # TCP speed
grip = np.array([plan.state(ti)[1] for ti in t])

# ------------------------------------------------------------------ verification
cart_err, wp_err = [], []
for s in plan.segs:
    if s.kind == "cart":
        for ti in np.linspace(s.t0, s.t0 + s.T, 200):
            cart_err.append(np.linalg.norm(R.fk(s.q_at(ti)) - s.p_des(ti)))
    for p in [s.p0, s.p1]:
        if p is not None:
            wp_err.append(np.linalg.norm(R.fk(R.ik(p)) - p))
pitch_err = np.abs(Q[:, 1] + Q[:, 2] + Q[:, 3] - R.TOOL_PITCH)
in_limits = np.all((Q >= R.Q_MIN - 1e-9) & (Q <= R.Q_MAX + 1e-9))

# clearance of the carried box above the table / pallet during transfers
min_box_bottom = np.inf
for s in plan.segs:
    if s.kind == "joint" and s.carrying >= 0:
        ts = np.linspace(s.t0, s.t0 + s.T, 400)
        z = np.array([R.fk(s.q_at(ti))[2] for ti in ts]) - BOX / 2
        min_box_bottom = min(min_box_bottom, z.min())
# empty-gripper moves: finger tips (TCP - 0.02 m) above box tops
min_tip = np.inf
for s in plan.segs:
    if s.kind == "joint" and s.carrying < 0:
        ts = np.linspace(s.t0, s.t0 + s.T, 400)
        z = np.array([R.fk(s.q_at(ti))[2] for ti in ts]) - 0.02
        min_tip = min(min_tip, z.min())

# velocity continuity: largest jump between consecutive samples
max_vel_jump = np.abs(np.diff(Qd, axis=0)).max()

summary = {
    "total_time_s": plan.T,
    "segments": len(plan.segs),
    "max_TCP_error_cartesian_mm": max(cart_err) * 1e3,
    "max_TCP_error_waypoints_mm": max(wp_err) * 1e3,
    "max_tool_pitch_error_deg": np.degrees(pitch_err.max()),
    "joint_limits_respected": bool(in_limits),
    "max_joint_speed_deg_s": np.degrees(np.abs(Qd).max(axis=0)).round(1).tolist(),
    "max_joint_acc_deg_s2": np.degrees(np.abs(Qdd).max(axis=0)).round(1).tolist(),
    "max_TCP_speed_m_s": V.max(),
    "min_carried_box_bottom_during_transfer_m": min_box_bottom,
    "min_finger_tip_height_empty_moves_m": min_tip,
    "max_joint_velocity_step_per_sample_deg_s": np.degrees(max_vel_jump),
}
print("=========== VERIFICATION SUMMARY ===========")
for k, v in summary.items():
    print(f"{k:48s}: {v}")
print("Segments:")
for s in plan.segs:
    print(f"  t = {s.t0:5.1f}-{s.t0+s.T:5.1f} s  [{s.kind:5s}]  {s.label}")

np.savetxt("trajectory.csv",
           np.column_stack([t, np.degrees(Q), np.degrees(Qd), P, grip]),
           delimiter=",", fmt="%.6f",
           header="t_s,q1_deg,q2_deg,q3_deg,q4_deg,q1d_deg_s,q2d_deg_s,q3d_deg_s,q4d_deg_s,x_m,y_m,z_m,grip_m",
           comments="")

# ------------------------------------------------------------------ plots
names = ["q1 base yaw", "q2 shoulder", "q3 elbow", "q4 wrist pitch"]
cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def shade(ax):
    for s in plan.segs:
        if s.kind == "cart":
            ax.axvspan(s.t0, s.t0 + s.T, color="0.92", lw=0)
        if s.kind == "hold" and "gripper" in s.label:
            ax.axvspan(s.t0, s.t0 + s.T, color="#fde9c8", lw=0)


fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
shade(axs[0]); shade(axs[1]); shade(axs[2])
for i in range(4):
    axs[0].plot(t, np.degrees(Q[:, i]), color=cols[i], label=names[i])
    axs[1].plot(t, np.degrees(Qd[:, i]), color=cols[i], label=names[i])
axs[2].plot(t, V, color="k", label="TCP speed")
ax2 = axs[2].twinx()
ax2.plot(t, P[:, 2], color="#9467bd", ls="--", label="TCP height z")
axs[0].set_ylabel("Joint angle [deg]")
axs[1].set_ylabel("Joint velocity [deg/s]")
axs[2].set_ylabel("TCP speed [m/s]")
ax2.set_ylabel("TCP height z [m]", color="#9467bd")
axs[2].set_xlabel("Time [s]")
axs[0].set_ylim(-125, 115)
axs[0].legend(ncol=4, fontsize=8, loc="upper center")
axs[2].set_ylim(0, 0.40); ax2.set_ylim(0, 0.34)
axs[2].legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
for a in axs:
    a.grid(alpha=0.3)
axs[0].set_title("Joint-space profiles of the pick-and-place task "
                 "(grey = straight-line Cartesian moves, orange = gripper actions)", fontsize=10)
fig.tight_layout()
fig.savefig("figures/joint_profiles.png", dpi=150)

# 3D TCP path
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(projection="3d")
ax.plot(P[:, 0], P[:, 1], P[:, 2], "k-", lw=1.2, label="TCP path")
for k, (pk, pl) in enumerate(zip(PICKS, PLACES)):
    ax.scatter(*pk, color="tab:green", s=40, label="pick points" if k == 0 else None)
    ax.scatter(*pl, color="tab:red", s=40, label="place points" if k == 0 else None)
ax.scatter(0, 0, 0, color="0.3", s=80, marker="s", label="robot base")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
ax.set_box_aspect((1, 1.2, 0.6))
ax.legend(fontsize=8)
ax.set_title("Tool centre point path (straight vertical approach and retreat)", fontsize=10)
fig.tight_layout()
fig.savefig("figures/tcp_path_3d.png", dpi=150)

# zoom on one segment boundary to show continuity of velocity
fig, ax = plt.subplots(figsize=(7, 3.2))
s = plan.segs[2]   # first straight-line descent
m = (t > s.t0 - 1.0) & (t < s.t0 + s.T + 1.0)
for i in range(4):
    ax.plot(t[m], np.degrees(Qd[m, i]), color=cols[i], label=names[i])
ax.axvline(s.t0, color="k", ls=":"); ax.axvline(s.t0 + s.T, color="k", ls=":")
ax.set_xlabel("Time [s]"); ax.set_ylabel("Joint velocity [deg/s]")
ax.set_title("Velocity is continuous across segment boundaries (dotted lines)", fontsize=10)
ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig("figures/velocity_continuity.png", dpi=150)
print("Saved trajectory.csv and figures/")
