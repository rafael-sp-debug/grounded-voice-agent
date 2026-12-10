#!/usr/bin/env python3
"""Render a short demo of a simulated humanoid performing conversational gestures.

The voice agent exposes body gestures as tool calls (``greet()``, ``talk()``,
``handshake()``, ``think()``, ``farewell()``). This script plays a scripted
sequence of those calls on a humanoid model from MuJoCo Menagerie and writes
an MP4 (and optionally a GIF) with a small overlay showing the agent output.

Physics fidelity is not the goal: the robot is posed kinematically (the
floating base stays at the model's ``stand`` keyframe, arm joints are set
directly and ``mj_forward`` updates the scene), which gives clean, stable
pose playback.

Gestures are written once in a robot-independent "semantic" arm space
(shoulder flexion, abduction, internal rotation, elbow flexion, wrist roll)
and mapped to each model's joints by name, with per-robot signs/offsets.
Keyframes are blended with minimum-jerk interpolation.

Example::

    MUJOCO_GL=egl python render_demo.py --menagerie /path/to/mujoco_menagerie \
        --robot unitree_g1 --out docs/media/g1_gesture_demo.mp4 \
        --gif docs/media/g1_gesture_demo.gif

Requirements: ``pip install mujoco imageio imageio-ffmpeg pillow numpy``
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

# --------------------------------------------------------------------------
# Robot-independent arm description
# --------------------------------------------------------------------------
# Semantic degrees of freedom per arm (radians):
#   flex  : shoulder flexion, + raises the arm forward/up
#   abd   : shoulder abduction, + moves the arm sideways away from the body
#   rot   : shoulder internal rotation, + turns the forearm towards the body
#   elbow : elbow flexion, 0 = straight arm, + bends the forearm up
#   wrist : wrist roll
SEMANTIC = ("flex", "abd", "rot", "elbow", "wrist")
Pose = Dict[str, Dict[str, float]]  # {"right": {...}, "left": {...}}

NEUTRAL_ARM = {"flex": 0.05, "abd": 0.18, "rot": 0.0, "elbow": 0.35, "wrist": 0.0}

# joint = sign * semantic + offset
JointMap = Dict[Tuple[str, str], Tuple[str, float, float]]

ROBOTS: Dict[str, JointMap] = {
    "unitree_g1": {
        ("right", "flex"): ("right_shoulder_pitch_joint", -1.0, 0.0),
        ("right", "abd"): ("right_shoulder_roll_joint", -1.0, 0.0),
        ("right", "rot"): ("right_shoulder_yaw_joint", 1.0, 0.0),
        ("right", "elbow"): ("right_elbow_joint", -1.0, math.pi / 2),
        ("right", "wrist"): ("right_wrist_roll_joint", 1.0, 0.0),
        ("left", "flex"): ("left_shoulder_pitch_joint", -1.0, 0.0),
        ("left", "abd"): ("left_shoulder_roll_joint", 1.0, 0.0),
        ("left", "rot"): ("left_shoulder_yaw_joint", -1.0, 0.0),
        ("left", "elbow"): ("left_elbow_joint", -1.0, math.pi / 2),
        ("left", "wrist"): ("left_wrist_roll_joint", -1.0, 0.0),
    },
    "apptronik_apollo": {
        ("right", "flex"): ("r_shoulder_fe", -1.0, 0.0),
        ("right", "abd"): ("r_shoulder_aa", -1.0, 0.0),
        ("right", "rot"): ("r_shoulder_ie", 1.0, 0.0),
        ("right", "elbow"): ("r_elbow_fe", -1.0, 0.0),
        ("right", "wrist"): ("r_wrist_roll", 1.0, 0.0),
        ("left", "flex"): ("l_shoulder_fe", -1.0, 0.0),
        ("left", "abd"): ("l_shoulder_aa", 1.0, 0.0),
        ("left", "rot"): ("l_shoulder_ie", -1.0, 0.0),
        ("left", "elbow"): ("l_elbow_fe", -1.0, 0.0),
        ("left", "wrist"): ("l_wrist_roll", -1.0, 0.0),
    },
}

ROBOT_TITLES = {"unitree_g1": "Unitree G1", "apptronik_apollo": "Apptronik Apollo"}


def arm(**kw: float) -> Dict[str, float]:
    """Arm pose: neutral values overridden by the given semantic angles."""
    out = dict(NEUTRAL_ARM)
    out.update(kw)
    return out


NEUTRAL: Pose = {"right": arm(), "left": arm()}


def min_jerk(s: float) -> float:
    """Minimum-jerk easing on [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def blend(a: Pose, b: Pose, s: float) -> Pose:
    w = min_jerk(s)
    return {
        side: {k: (1 - w) * a[side][k] + w * b[side][k] for k in SEMANTIC}
        for side in ("right", "left")
    }


# --------------------------------------------------------------------------
# Gestures
# --------------------------------------------------------------------------
@dataclass
class Gesture:
    """A gesture: keyframes (time, pose) plus an optional periodic overlay."""

    name: str
    tool_line: str
    status_line: str
    keys: List[Tuple[float, Pose]]
    overlay: Optional[Callable[[float, Pose], Pose]] = None
    duration: float = field(init=False)

    def __post_init__(self) -> None:
        self.duration = self.keys[-1][0]

    def pose(self, t: float) -> Pose:
        keys = self.keys
        p = keys[-1][1]
        for (t0, p0), (t1, p1) in zip(keys, keys[1:]):
            if t <= t1:
                p = blend(p0, p1, (t - t0) / max(t1 - t0, 1e-6))
                break
        return self.overlay(t, p) if self.overlay else p


def envelope(t: float, t_in: float, t_out: float, ramp: float = 0.35) -> float:
    """Smooth 0->1->0 window used to fade periodic motions in and out."""
    return min_jerk((t - t_in) / ramp) * (1.0 - min_jerk((t - (t_out - ramp)) / ramp))


def wave_overlay(t0: float, t1: float, freq: float = 1.6) -> Callable[[float, Pose], Pose]:
    def f(t: float, p: Pose) -> Pose:
        e = envelope(t, t0, t1)
        ph = 2 * math.pi * freq * (t - t0)
        p["right"]["abd"] += 0.22 * e * math.sin(ph)
        p["right"]["elbow"] += 0.12 * e * math.sin(ph + 0.8)
        p["right"]["wrist"] += 0.35 * e * math.sin(ph)
        return p

    return f


RAISED = arm(flex=1.55, abd=0.25, rot=0.0, elbow=1.0, wrist=0.0)


def greet(duration: float = 3.6) -> Gesture:
    """Right-hand wave."""
    keys = [
        (0.0, NEUTRAL),
        (0.8, {"right": RAISED, "left": arm(elbow=0.45)}),
        (duration - 0.8, {"right": RAISED, "left": arm(elbow=0.45)}),
        (duration, NEUTRAL),
    ]
    return Gesture("greet", "tool_call: greet()", 'say: "Hi! Nice to meet you."',
                   keys, wave_overlay(0.8, duration - 0.8))


def talk(duration: float = 5.0) -> Gesture:
    """Subtle alternating beat gestures with both forearms forward."""
    base = arm(flex=0.25, abd=0.25, rot=0.0, elbow=1.35, wrist=0.0)
    pose = {"right": dict(base), "left": dict(base)}

    def f(t: float, p: Pose) -> Pose:
        e = envelope(t, 0.7, duration - 0.7)
        ph = 2 * math.pi * 1.1 * t
        for side, off in (("right", 0.0), ("left", math.pi)):
            beat = math.sin(ph + off)
            p[side]["flex"] += 0.10 * e * beat
            p[side]["elbow"] += 0.20 * e * max(beat, -0.3)
            p[side]["rot"] += 0.10 * e * math.sin(0.5 * ph + off)
            p[side]["wrist"] += 0.25 * e * beat
        return p

    keys = [(0.0, NEUTRAL), (0.8, pose), (duration - 0.8, pose), (duration, NEUTRAL)]
    return Gesture("talk", "tool_call: talk()", "speaking…", keys, f)


def handshake(duration: float = 3.4) -> Gesture:
    """Extend the right arm forward, with a gentle pump."""
    reach = arm(flex=1.1, abd=0.1, rot=0.05, elbow=0.45, wrist=0.3)
    pose = {"right": reach, "left": arm(elbow=0.4)}

    def f(t: float, p: Pose) -> Pose:
        e = envelope(t, 1.1, duration - 0.9, ramp=0.3)
        p["right"]["flex"] += 0.08 * e * math.sin(2 * math.pi * 1.8 * (t - 1.1))
        return p

    keys = [(0.0, NEUTRAL), (1.0, pose), (duration - 0.9, pose), (duration, NEUTRAL)]
    return Gesture("handshake", "tool_call: handshake()", 'say: "Pleasure to meet you."',
                   keys, f)


def think(duration: float = 3.4) -> Gesture:
    """Right hand towards the chin, left arm folded across the waist."""
    chin = arm(flex=0.6, abd=0.05, rot=0.45, elbow=2.3, wrist=0.0)
    fold = arm(flex=0.35, abd=0.12, rot=0.75, elbow=1.45, wrist=0.0)
    pose = {"right": chin, "left": fold}

    def f(t: float, p: Pose) -> Pose:
        e = envelope(t, 1.0, duration - 0.9, ramp=0.4)
        p["right"]["wrist"] += 0.15 * e * math.sin(2 * math.pi * 0.7 * (t - 1.0))
        return p

    keys = [(0.0, NEUTRAL), (1.0, pose), (duration - 0.9, pose), (duration, NEUTRAL)]
    return Gesture("think", "tool_call: think()", "searching knowledge base…", keys, f)


def farewell(duration: float = 3.0) -> Gesture:
    g = greet(duration)
    g.name, g.tool_line, g.status_line = "farewell", "tool_call: farewell()", 'say: "Goodbye, see you soon!"'
    return g


def idle(duration: float, status: str) -> Gesture:
    return Gesture("idle", "", status, [(0.0, NEUTRAL), (duration, NEUTRAL)])


def script() -> List[Gesture]:
    return [
        idle(0.8, "listening…"),
        greet(),
        talk(4.5),
        handshake(),
        think(),
        farewell(),
        idle(0.8, "listening…"),
    ]


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
class Poser:
    """Maps semantic arm poses onto model joints (looked up by name)."""

    def __init__(self, model: mujoco.MjModel, jmap: JointMap):
        self.model = model
        self.entries = []
        for (side, sem), (jname, sign, offset) in jmap.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise KeyError(f"joint '{jname}' not found in model")
            lo, hi = model.jnt_range[jid]
            self.entries.append((side, sem, model.jnt_qposadr[jid], sign, offset, lo, hi))

    def apply(self, qpos: np.ndarray, pose: Pose) -> None:
        for side, sem, adr, sign, offset, lo, hi in self.entries:
            qpos[adr] = np.clip(sign * pose[side][sem] + offset, lo, hi)


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                 "LiberationMono-Regular.ttf", "Menlo.ttc", "consola.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_overlay(frame: np.ndarray, lines: List[str], title: str, font, small) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = img.size
    pad, gap = int(h * 0.018), int(h * 0.008)
    lines = [ln for ln in lines if ln]
    widths = [d.textlength(ln, font=font) for ln in lines]
    line_h = font.size + gap
    box_w = int(max(widths + [0]) + 2 * pad)
    box_h = int(len(lines) * line_h - gap + 2 * pad)
    x0 = y0 = int(h * 0.03)
    d.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=int(pad * 0.6),
                        fill=(20, 22, 26, 170))
    for i, (ln, _) in enumerate(zip(lines, widths)):
        color = (255, 255, 255, 255) if i == 0 else (205, 210, 215, 255)
        d.text((x0 + pad, y0 + pad + i * line_h), ln, font=font, fill=color)
    # small model caption, bottom-right
    tw = d.textlength(title, font=small)
    d.text((w - tw - x0, h - x0 - small.size), title, font=small, fill=(235, 238, 242, 150))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))


def render(menagerie: Path, robot: str, out: Path, gif: Optional[Path],
           width: int, height: int, fps: int, gif_width: int, gif_fps: int) -> None:
    scene = menagerie / robot / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    mujoco.mj_resetDataKeyframe(model, data, max(key, 0))
    mujoco.mj_forward(model, data)
    stand_qpos = data.qpos.copy()
    poser = Poser(model, ROBOTS[robot])

    # Camera: front 3/4 view from the robot's right side (robot faces +x).
    top = max(data.geom_xpos[:, 2].max(), data.xpos[:, 2].max()) + 0.08
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.54 * top]
    cam.distance = 1.6 * top
    cam.azimuth = 150.0
    cam.elevation = -8.0

    renderer = mujoco.Renderer(model, height=height, width=width)
    font = load_font(max(12, int(height * 0.032)))
    small = load_font(max(10, int(height * 0.022)))
    title = f"{ROBOT_TITLES.get(robot, robot)} · MuJoCo"

    gestures = script()
    total = sum(g.duration for g in gestures)
    n_frames = int(round(total * fps))
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=8)
    gif_frames = []
    gif_step = fps / gif_fps
    next_gif = 0.0

    for i in range(n_frames):
        t = i / fps
        acc = 0.0
        for g in gestures:
            if t < acc + g.duration or g is gestures[-1]:
                break
            acc += g.duration
        pose = g.pose(t - acc)
        data.qpos[:] = stand_qpos
        poser.apply(data.qpos, pose)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        frame = renderer.render()
        frame = draw_overlay(frame, [g.tool_line or g.status_line,
                                     g.status_line if g.tool_line else ""], title, font, small)
        writer.append_data(frame)
        if gif is not None and i >= next_gif:
            next_gif += gif_step
            im = Image.fromarray(frame)
            gh = int(round(height * gif_width / width / 2) * 2)
            gif_frames.append(im.resize((gif_width, gh), Image.LANCZOS))
    writer.close()
    renderer.close()

    if gif is not None and gif_frames:
        gif.parent.mkdir(parents=True, exist_ok=True)
        palette_src = gif_frames[len(gif_frames) // 3].quantize(colors=128, method=Image.MEDIANCUT)
        frames = [f.quantize(palette=palette_src, dither=Image.Dither.NONE) for f in gif_frames]
        frames[0].save(gif, save_all=True, append_images=frames[1:], loop=0,
                       duration=int(round(1000 / gif_fps)), optimize=True, disposal=1)
    print(f"wrote {out} ({total:.1f}s, {n_frames} frames)" + (f" and {gif}" if gif else ""))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--menagerie", type=Path, required=True,
                   help="path to a clone of google-deepmind/mujoco_menagerie")
    p.add_argument("--robot", choices=sorted(ROBOTS), default="unitree_g1")
    p.add_argument("--out", type=Path, required=True, help="output .mp4 path")
    p.add_argument("--gif", type=Path, default=None, help="optional output .gif path")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--gif-width", type=int, default=480)
    p.add_argument("--gif-fps", type=int, default=15)
    a = p.parse_args()
    render(a.menagerie, a.robot, a.out, a.gif, a.width, a.height, a.fps, a.gif_width, a.gif_fps)


if __name__ == "__main__":
    main()
