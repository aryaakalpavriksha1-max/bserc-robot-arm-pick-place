"""
render_video.py - render the autonomous pick-and-place simulation to a 60 s MP4 (30 fps).
Left: 3D view of the URDF robot model. Right: live joint angles and TCP speed with a time cursor.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import robot as R
from trajectory import Plan, BOX, PALLET_H, PICKS, PLACES

FPS = 30
plan = Plan()
N = int(round(plan.T * FPS))
if len(sys.argv) > 1:
    N = int(sys.argv[1])          # quick test with a few frames
T_all = np.arange(N) / FPS

# precompute
tt = np.linspace(0, plan.T, 1201)
Qs = np.array([plan.state(t)[0] for t in tt])
Ps = np.array([R.fk(q) for q in Qs])
Vs = np.linalg.norm(np.gradient(Ps, tt, axis=0), axis=1)


def cube(center, size, yaw, h=None):
    """Faces of a box (size x size x h) centred at center, rotated by yaw about z."""
    h = size if h is None else h
    sx, sy = (size, size) if np.isscalar(size) else size
    dx, dy, dz = sx / 2, sy / 2, h / 2
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    v = np.array([[x, y, z] for x in (-dx, dx) for y in (-dy, dy) for z in (-dz, dz)]) @ Rz.T + center
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [v[i] for i in idx]


fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
ax = fig.add_axes([-0.05, -0.05, 0.75, 1.0], projection="3d", computed_zorder=False)
axq = fig.add_axes([0.715, 0.56, 0.27, 0.33])
axv = fig.add_axes([0.715, 0.19, 0.27, 0.28])

# ---- static scene
ax.set_xlim(-0.25, 0.60); ax.set_ylim(-0.50, 0.55); ax.set_zlim(0, 0.60)
ax.set_box_aspect((0.85, 1.05, 0.60), zoom=1.0)
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
table = Poly3DCollection([[[-0.25, -0.50, 0], [0.60, -0.50, 0], [0.60, 0.55, 0], [-0.25, 0.55, 0]]],
                         facecolor="#e6dfd3", edgecolor="none", zorder=0)
ax.add_collection3d(table)
pallet = Poly3DCollection(cube(np.array([0.17, 0.41, PALLET_H / 2]), (0.26, 0.18), 0.0, PALLET_H),
                          facecolor="#c08a4f", edgecolor="#6b4422", lw=0.5, zorder=1)
ax.add_collection3d(pallet)
base = Poly3DCollection(cube(np.array([0, 0, 0.03]), 0.12, 0.0, 0.06), facecolor="#444444", edgecolor="k", lw=0.5, zorder=2)
ax.add_collection3d(base)
for p in PICKS:
    ax.plot([p[0] - 0.04, p[0] + 0.04], [p[1], p[1]], [0.001, 0.001], color="tab:green", lw=1, zorder=1)
    ax.plot([p[0], p[0]], [p[1] - 0.04, p[1] + 0.04], [0.001, 0.001], color="tab:green", lw=1, zorder=1)

# ---- dynamic artists
col_line, = ax.plot([], [], [], color="#777777", lw=10, solid_capstyle="round", zorder=5)
arm_line, = ax.plot([], [], [], color="#f07f13", lw=8, solid_capstyle="round", zorder=6)
wrist_line, = ax.plot([], [], [], color="#2958b8", lw=6, solid_capstyle="round", zorder=7)
joints = ax.scatter([], [], [], color="k", s=55, depthshade=False, zorder=8)
palm_line, = ax.plot([], [], [], color="#2958b8", lw=5, zorder=7)
f1_line, = ax.plot([], [], [], color="#111111", lw=4, zorder=9)
f2_line, = ax.plot([], [], [], color="#111111", lw=4, zorder=9)
trail, = ax.plot([], [], [], color="tab:purple", lw=1.2, alpha=0.8, zorder=4)
box_cols = ["#2ca02c", "#1f77b4"]
boxes = [Poly3DCollection(cube(PICKS[k], BOX, 0), facecolor=box_cols[k], edgecolor="k", lw=0.5, zorder=3)
         for k in range(2)]
for b in boxes:
    ax.add_collection3d(b)

title = fig.text(0.02, 0.95, "Autonomous pick-and-place: 4-DOF arm (URDF model), analytical IK, cubic trajectories",
                 fontsize=13, weight="bold")
phase = fig.text(0.02, 0.905, "", fontsize=12, color="#b03000")
clock = fig.text(0.47, 0.905, "", fontsize=12, family="monospace")

names = ["q1 base", "q2 shoulder", "q3 elbow", "q4 wrist"]
for i in range(4):
    axq.plot(tt, np.degrees(Qs[:, i]), lw=1.2, label=names[i])
axq.set_ylabel("Joint angle [deg]"); axq.set_xlim(0, plan.T); axq.grid(alpha=0.3)
axq.set_ylim(-125, 115)
axq.legend(fontsize=7, ncol=4, loc="upper center")
axv.plot(tt, Vs, color="k", lw=1.2)
axv.set_ylabel("TCP speed [m/s]"); axv.set_xlabel("Time [s]"); axv.set_xlim(0, plan.T); axv.grid(alpha=0.3)
axv.set_ylim(0, 0.35)
cur_q = axq.axvline(0, color="r", lw=1.5)
cur_v = axv.axvline(0, color="r", lw=1.5)
info = fig.text(0.70, 0.03, "", fontsize=9, family="monospace")

trail_pts = []


def draw(fi):
    t = T_all[fi]
    q, g, seg = plan.state(t)
    F = R.fk_all(q)
    o = [f[:3, 3] for f in F]        # base, shoulder, elbow, wrist, TCP
    tcp = o[4]
    palm = tcp + np.array([0, 0, 0.035])
    n = np.array([-np.sin(q[0]), np.cos(q[0]), 0.0])

    col_line.set_data_3d([0, 0], [0, 0], [0.06, o[1][2]])
    arm_line.set_data_3d([o[1][0], o[2][0], o[3][0]], [o[1][1], o[2][1], o[3][1]], [o[1][2], o[2][2], o[3][2]])
    wrist_line.set_data_3d([o[3][0], palm[0]], [o[3][1], palm[1]], [o[3][2], palm[2]])
    J = np.array([o[1], o[2], o[3]])
    joints._offsets3d = (J[:, 0], J[:, 1], J[:, 2])
    a, b = palm - n * (g / 2 + 0.008), palm + n * (g / 2 + 0.008)
    palm_line.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])
    for line, sgn in ((f1_line, -1), (f2_line, 1)):
        top = palm + sgn * n * (g / 2 + 0.004)
        bot = tcp + np.array([0, 0, -0.022]) + sgn * n * (g / 2 + 0.004)
        line.set_data_3d([top[0], bot[0]], [top[1], bot[1]], [top[2], bot[2]])

    trail_pts.append(tcp)
    TP = np.array(trail_pts[-150:])
    trail.set_data_3d(TP[:, 0], TP[:, 1], TP[:, 2])

    for k in range(2):
        c, yaw = plan.box_pose(k, t, q)
        boxes[k].set_verts(cube(c, BOX, yaw))

    ax.view_init(elev=24, azim=-65 + 50 * t / plan.T)
    phase.set_text(seg.label)
    clock.set_text(f"t = {t:5.1f} s")
    cur_q.set_xdata([t, t]); cur_v.set_xdata([t, t])
    info.set_text("q = [" + ", ".join(f"{v:6.1f}" for v in np.degrees(q)) + "] deg\n"
                  f"TCP = ({tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f}) m   grip = {g*1000:4.0f} mm")


writer = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264",
                      extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"])
out = "pick_and_place_simulation.mp4" if len(sys.argv) == 1 else "test.mp4"
with writer.saving(fig, out, dpi=100):
    for fi in range(N):
        draw(fi)
        writer.grab_frame()
        if fi % 300 == 0:
            print(f"frame {fi}/{N}", flush=True)
if len(sys.argv) > 1:
    fig.savefig("frame_test.png")
print("saved", out)
