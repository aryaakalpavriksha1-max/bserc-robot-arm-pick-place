"""
test_kinematics.py - verification of the kinematic solver.

Test 1: IK -> FK round trip on 5000 random reachable targets (error must be < 1 mm).
Test 2: FK from the URDF file (parsed independently) == FK from the DH table.
Test 3: FK -> IK -> FK on random joint vectors (solution consistency).
"""
import xml.etree.ElementTree as ET
import numpy as np
import robot as R

rng = np.random.default_rng(7)


# ---------------------------------------------------------- URDF forward kinematics
def rot_axis(axis, ang):
    """Rodrigues rotation matrix about a unit axis."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def urdf_chain(path):
    root = ET.parse(path).getroot()
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else "0 0 0".split())]
        ax = j.find("axis")
        axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1]
        joints.append((j.get("name"), j.get("type"), np.array(xyz), np.array(axis)))
    return joints


def urdf_fk(joints, q):
    T = np.eye(4)
    k = 0
    for name, jtype, xyz, axis in joints:
        Tj = np.eye(4)
        Tj[:3, 3] = xyz
        if jtype == "revolute":
            Tj[:3, :3] = rot_axis(axis, q[k])
            k += 1
        T = T @ Tj
    return T[:3, 3]


def random_reachable(n):
    pts = []
    while len(pts) < n:
        p = np.array([rng.uniform(-0.75, 0.75), rng.uniform(-0.75, 0.75), rng.uniform(-0.1, 0.7)])
        try:
            R.ik(p)
            pts.append(p)
        except R.IKError:
            pass
    return np.array(pts)


if __name__ == "__main__":
    # Test 1
    P = random_reachable(5000)
    err = np.array([np.linalg.norm(R.fk(R.ik(p)) - p) for p in P])
    pitch_err = np.array([abs(R.tool_pitch(R.ik(p)) - R.TOOL_PITCH) for p in P])
    print(f"Test 1  IK->FK round trip, {len(P)} targets: "
          f"max error = {err.max()*1e3:.3e} mm, mean = {err.mean()*1e3:.3e} mm, "
          f"max tool-pitch error = {np.degrees(pitch_err.max()):.2e} deg  -> {'PASS' if err.max() < 1e-3 else 'FAIL'}")

    # Test 2
    chain = urdf_chain("arm4dof.urdf")
    Q = rng.uniform(R.Q_MIN, R.Q_MAX, size=(5000, 4))
    d = np.array([np.linalg.norm(urdf_fk(chain, q) - R.fk(q)) for q in Q])
    print(f"Test 2  URDF FK vs DH FK, {len(Q)} random configs: max difference = {d.max()*1e3:.3e} mm"
          f"  -> {'PASS' if d.max() < 1e-6 else 'FAIL'}")

    # Test 3: configurations with the tool pointing down
    ok, worst = 0, 0.0
    for q in Q:
        q = q.copy()
        q[3] = R.TOOL_PITCH - q[1] - q[2]
        if not (R.Q_MIN[3] <= q[3] <= R.Q_MAX[3]):
            continue
        p = R.fk(q)
        try:
            q2 = R.ik(p)
        except R.IKError:
            continue
        worst = max(worst, np.linalg.norm(R.fk(q2) - p))
        ok += 1
    print(f"Test 3  FK->IK->FK on {ok} tool-down configs: max error = {worst*1e3:.3e} mm"
          f"  -> {'PASS' if worst < 1e-3 else 'FAIL'}")

    # Workspace summary
    print(f"Reach: horizontal TCP radius {np.hypot(P[:,0], P[:,1]).min():.3f}-{np.hypot(P[:,0], P[:,1]).max():.3f} m,"
          f" TCP height {P[:,2].min():.3f}-{P[:,2].max():.3f} m (sampled)")
    np.save("workspace_samples.npy", P)
