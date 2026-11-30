"""
robot.py - 4-DOF articulated manipulator: DH model, forward and inverse kinematics.

Joints: 1 base yaw | 2 shoulder pitch | 3 elbow pitch | 4 wrist pitch
Standard (distal) Denavit-Hartenberg convention: T_i = Rz(theta) Tz(d) Tx(a) Rx(alpha)
"""
import numpy as np

# ---------------------------------------------------------------- parameters
D1 = 0.30   # base column height                [m]
L2 = 0.35   # upper arm (shoulder -> elbow)     [m]
L3 = 0.30   # forearm   (elbow -> wrist)        [m]
L4 = 0.12   # wrist -> tool centre point (TCP)  [m]

# DH table rows: (d, a, alpha); theta_i is the joint variable
DH = np.array([
    [D1, 0.0, np.pi / 2],
    [0.0, L2, 0.0],
    [0.0, L3, 0.0],
    [0.0, L4, 0.0],
])

# joint limits [rad]
Q_MIN = np.radians([-170.0, -10.0, -160.0, -150.0])
Q_MAX = np.radians([170.0, 130.0, 0.0, 150.0])

TOOL_PITCH = -np.pi / 2   # tool pointing straight down: theta2+theta3+theta4 = -90 deg


def dh_transform(theta, d, a, alpha):
    """Homogeneous transform of one DH row."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def fk_all(q):
    """Return list of 5 transforms: base frame 0 and frames 1..4 (frame 4 = TCP)."""
    T = np.eye(4)
    frames = [T.copy()]
    for qi, (d, a, al) in zip(q, DH):
        T = T @ dh_transform(qi, d, a, al)
        frames.append(T.copy())
    return frames


def fk(q):
    """TCP position (3,) for joint vector q (4,)."""
    return fk_all(q)[-1][:3, 3]


class IKError(ValueError):
    pass


def ik(p, elbow_up=True):
    """
    Closed-form inverse kinematics for a TCP position p = (x, y, z) with the tool
    pointing straight down. Returns q (4,) in rad.

    1. Wrist centre: the tool hangs vertically, so  w = p + [0, 0, L4].
    2. theta1 = atan2(y, x)          (arm plane faces the target)
    3. Planar 2-link problem for (r, s) = (sqrt(x^2+y^2), z_w - D1):
         cos(theta3) = (r^2 + s^2 - L2^2 - L3^2) / (2 L2 L3)
         theta3 = -acos(...) for elbow-up
         theta2 = atan2(s, r) - atan2(L3 sin theta3, L2 + L3 cos theta3)
    4. theta4 = -90 deg - theta2 - theta3 (keeps the gripper vertical)
    """
    x, y, z = p
    zw = z + L4
    th1 = np.arctan2(y, x)
    r = np.hypot(x, y)
    s = zw - D1
    c3 = (r**2 + s**2 - L2**2 - L3**2) / (2 * L2 * L3)
    if c3 > 1 + 1e-12 or c3 < -1 - 1e-12:
        raise IKError(f"target {p} is out of reach")
    c3 = np.clip(c3, -1.0, 1.0)
    s3 = -np.sqrt(1 - c3**2) if elbow_up else np.sqrt(1 - c3**2)
    th3 = np.arctan2(s3, c3)
    th2 = np.arctan2(s, r) - np.arctan2(L3 * s3, L2 + L3 * c3)
    th4 = TOOL_PITCH - th2 - th3
    q = np.array([th1, th2, th3, th4])
    if np.any(q < Q_MIN - 1e-9) or np.any(q > Q_MAX + 1e-9):
        raise IKError(f"target {p} needs q = {np.degrees(q).round(1)} deg, outside joint limits")
    return q


def tool_pitch(q):
    """Absolute pitch of the last link in the arm plane (should be -90 deg)."""
    return q[1] + q[2] + q[3]


if __name__ == "__main__":
    print("DH table (theta_i variable):")
    print(" i     d[m]    a[m]  alpha[deg]")
    for i, (d, a, al) in enumerate(DH, 1):
        print(f" {i}  {d:6.3f}  {a:6.3f}  {np.degrees(al):8.1f}")
    q = np.radians([30, 45, -60, -75])
    p = fk(q)
    print("FK(30,45,-60,-75 deg) =", p.round(5))
    print("IK back            =", np.degrees(ik(p)).round(6))
