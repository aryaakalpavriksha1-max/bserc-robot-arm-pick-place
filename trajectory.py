"""
trajectory.py - autonomous pick-and-place task planner with cubic time scaling.

Every motion segment uses the cubic profile  s(tau) = 3 tau^2 - 2 tau^3,  tau = t/T,
which starts and ends at rest (s'(0) = s'(1) = 0), so joint velocities are continuous.

Segment types
  joint : point-to-point move in joint space   q(t) = q0 + (q1 - q0) s(tau)
  cart  : straight-line TCP move (approach / retreat), p(t) = p0 + (p1 - p0) s(tau),
          joint angles from closed-form IK at every instant
  hold  : robot still; the gripper opens or closes
"""
from dataclasses import dataclass, field
import numpy as np
import robot as R

# ------------------------------------------------------------------ scene definition
BOX = 0.05                     # cube side [m]
PALLET_H = 0.04                # place pallet height [m]
HOVER_Z = 0.20                 # TCP height above every pick / place point [m]
GRIP_OPEN, GRIP_CLOSED = 0.09, BOX   # finger separation [m]

PICKS = [np.array([0.42, -0.20, BOX / 2]),            # box A on the table
         np.array([0.34, -0.36, BOX / 2])]            # box B on the table
PLACES = [np.array([0.12, 0.44, PALLET_H + BOX / 2]),  # slots on the pallet
          np.array([0.22, 0.38, PALLET_H + BOX / 2])]
Q_HOME = np.radians([0.0, 60.0, -110.0, -40.0])        # tool pitch = -90 deg

# durations [s] (total = 60 s)
T_HOLD_START, T_HOLD_END = 1.5, 1.5
T_MOVE, T_APPROACH, T_GRIP, T_TRANSFER = 5.0, 3.0, 1.5, 6.0


def s_cubic(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 3 * tau**2 - 2 * tau**3


@dataclass
class Segment:
    kind: str            # 'joint' | 'cart' | 'hold'
    T: float
    label: str
    q0: np.ndarray = None
    q1: np.ndarray = None
    p0: np.ndarray = None
    p1: np.ndarray = None
    grip0: float = GRIP_OPEN
    grip1: float = GRIP_OPEN
    carrying: int = -1   # index of box held during this segment (-1 = none)
    t0: float = 0.0

    def q_at(self, t):
        tau = (t - self.t0) / self.T
        if self.kind == "joint":
            return self.q0 + (self.q1 - self.q0) * s_cubic(tau)
        if self.kind == "cart":
            return R.ik(self.p_des(t))
        return self.q0.copy()

    def p_des(self, t):
        """Desired TCP position (only defined for Cartesian segments)."""
        tau = (t - self.t0) / self.T
        return self.p0 + (self.p1 - self.p0) * s_cubic(tau)

    def grip_at(self, t):
        tau = (t - self.t0) / self.T
        return self.grip0 + (self.grip1 - self.grip0) * s_cubic(tau)


def build_plan():
    segs = []
    q = Q_HOME.copy()
    grip = GRIP_OPEN

    def add(seg):
        segs.append(seg)

    add(Segment("hold", T_HOLD_START, "Start: home position", q0=q, grip0=grip, grip1=grip))
    for k, (pick, place) in enumerate(zip(PICKS, PLACES)):
        name = "AB"[k]
        above_pick = pick + [0, 0, HOVER_Z]
        above_place = place + [0, 0, HOVER_Z]
        q_ap = R.ik(above_pick)
        add(Segment("joint", T_MOVE, f"Box {name}: move above pick point", q0=q, q1=q_ap))
        add(Segment("cart", T_APPROACH, f"Box {name}: straight-line descent", p0=above_pick, p1=pick))
        q_pick = R.ik(pick)
        add(Segment("hold", T_GRIP, f"Box {name}: close gripper", q0=q_pick, grip0=GRIP_OPEN, grip1=GRIP_CLOSED))
        add(Segment("cart", T_APPROACH, f"Box {name}: lift", p0=pick, p1=above_pick,
                    grip0=GRIP_CLOSED, grip1=GRIP_CLOSED, carrying=k))
        q_apl = R.ik(above_place)
        add(Segment("joint", T_TRANSFER, f"Box {name}: transfer to pallet", q0=q_ap, q1=q_apl,
                    grip0=GRIP_CLOSED, grip1=GRIP_CLOSED, carrying=k))
        add(Segment("cart", T_APPROACH, f"Box {name}: straight-line descent", p0=above_place, p1=place,
                    grip0=GRIP_CLOSED, grip1=GRIP_CLOSED, carrying=k))
        q_place = R.ik(place)
        add(Segment("hold", T_GRIP, f"Box {name}: open gripper", q0=q_place, grip0=GRIP_CLOSED,
                    grip1=GRIP_OPEN, carrying=k))
        add(Segment("cart", T_APPROACH, f"Box {name}: retreat", p0=place, p1=above_place))
        q = q_apl
    add(Segment("joint", T_MOVE, "Return home", q0=q, q1=Q_HOME))
    add(Segment("hold", T_HOLD_END, "Task complete", q0=Q_HOME))

    t = 0.0
    for s in segs:
        s.t0 = t
        t += s.T
    return segs, t


class Plan:
    """Evaluate the whole task at any time t."""

    def __init__(self):
        self.segs, self.T = build_plan()
        self.t_edges = np.array([s.t0 for s in self.segs] + [self.T])
        # where each box ends up: grasp/release times
        self.grasp_t, self.release_t = {}, {}
        for s in self.segs:
            if s.kind == "hold" and "close" in s.label:
                self.grasp_t["AB".index(s.label[4])] = s.t0 + s.T
            if s.kind == "hold" and "open" in s.label:
                self.release_t["AB".index(s.label[4])] = s.t0 + s.T

    def seg_at(self, t):
        i = int(np.clip(np.searchsorted(self.t_edges, t, side="right") - 1, 0, len(self.segs) - 1))
        return self.segs[i]

    def state(self, t):
        s = self.seg_at(t)
        return s.q_at(t), s.grip_at(t), s

    def box_pose(self, k, t, q=None):
        """Centre position and yaw of box k at time t.
        Boxes are laid out square to the gripper's approach direction, rotate with the
        base joint while carried, and keep the release yaw on the pallet."""
        if t < self.grasp_t[k]:
            return PICKS[k].copy(), R.ik(PICKS[k])[0]
        if t >= self.release_t[k]:
            return PLACES[k].copy(), R.ik(PLACES[k])[0]
        if q is None:
            q, _, _ = self.state(t)
        return R.fk(q), q[0]
