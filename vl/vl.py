"""VL v0 core (M0): parser, scene model, raster + SVG renderer, rule checker. Grammar: docs/design.md.

Conventions (from the doc's GD example: "box ground at (0, 400) size 1200x80" + "spike1 above ground gap 0 !"
with the spike at y 370 and height 30): `at` is the TOP-LEFT of the bounding box, y grows downward.
A poly with no points is an upward triangle (a spike). Timing: shapes are drawn at t = 0 unless render(t) is asked.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

KINDS = {"box", "circle", "text", "line", "poly", "region", "rig", "shadow"}
RELS = {"inside", "left-of", "right-of", "above", "below", "align-x", "align-y", "in-front-of",
        "shadow-of", "part-of", "touches", "overlaps"}
EASES = {"linear", "ease-in", "ease-out", "ease-in-out", "back", "bounce"}


class VLError(Exception):
    def __init__(self, msg, line=None):
        super().__init__(f"line {line}: {msg}" if line else msg)
        self.line = line


@dataclass
class Shape:
    kind: str
    name: str
    x: float = 0.0
    y: float = 0.0
    w: float = 10.0
    h: float = 10.0
    depth: float | None = None
    turn: tuple | None = None
    fill: str | None = None
    stroke: str | None = None
    stroke_w: float = 1.0
    opacity: float = 1.0
    texture: list | None = None
    state: str | None = None
    says: str | None = None
    value: float | None = None
    conf: float = 1.0
    line: int = 0

    @property
    def box(self):
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass
class Relation:
    a: str
    rel: str
    b: str
    gap: float | None = None
    strict: bool = False
    conf: float = 1.0
    line: int = 0


@dataclass
class Step:
    action: str
    args: list
    duration: float | None = None
    ease: str | None = None
    joiner: str = "then"


@dataclass
class Anim:
    target: str
    at: float = 0.0
    duration: float | None = None
    ease: str | None = None
    steps: list = field(default_factory=list)
    loop: bool = False
    line: int = 0


@dataclass
class Scene:
    palette: dict = field(default_factory=dict)
    shapes: dict = field(default_factory=dict)
    order: list = field(default_factory=list)
    relations: list = field(default_factory=list)
    groups: dict = field(default_factory=dict)
    swarms: dict = field(default_factory=dict)
    eases: dict = field(default_factory=dict)
    anims: list = field(default_factory=list)
    cameras: list = field(default_factory=list)
    cuts: list = field(default_factory=list)


# ---------------------------------------------------------------- tokenizer
TOKEN = re.compile(r'''\s*(?:
    (?P<str>"(?:[^"\\]|\\.)*")|
    (?P<color>\#[0-9A-Fa-f]{8}|\#[0-9A-Fa-f]{6})|
    (?P<size>-?\d+(?:\.\d+)?x-?\d+(?:\.\d+)?)|
    (?P<time>-?\d+(?:\.\d+)?s\b)|
    (?P<num>-?\d+(?:\.\d+)?)|
    (?P<word>[A-Za-z_][A-Za-z0-9_\-]*\(?)|
    (?P<punct>[{}(),=!^*/+\-])
)''', re.X)


def tokenize(text: str):
    """Tokens with line numbers. Comments start with # followed by a space or end of line."""
    out = []
    for ln, raw in enumerate(text.splitlines(), 1):
        line = re.sub(r"#(\s.*)?$", "", raw) if not re.search(r"#[0-9A-Fa-f]{6}", raw) else _strip_comment(raw)
        pos = 0
        while pos < len(line):
            if line[pos:].strip() == "":
                break
            m = TOKEN.match(line, pos)
            if not m or m.end() == pos:
                raise VLError(f"cannot read {line[pos:pos+15]!r}", ln)
            kind = m.lastgroup
            val = m.group(kind)
            if kind == "word" and val.endswith("("):
                out.append(("word", val[:-1], ln))
                out.append(("punct", "(", ln))
            else:
                out.append((kind, val, ln))
            pos = m.end()
    return out


def _strip_comment(raw):
    # a '#' that starts a hex colour is not a comment
    i = 0
    while True:
        j = raw.find("#", i)
        if j < 0:
            return raw
        if re.match(r"#[0-9A-Fa-f]{6}", raw[j:]):
            i = j + 1
            continue
        return raw[:j]


# ---------------------------------------------------------------- parser
class Parser:
    def __init__(self, text):
        self.t = tokenize(text)
        self.i = 0
        self.scene = Scene()

    # helpers
    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None, self.t[-1][2] if self.t else 0)

    def next(self):
        tok = self.peek()
        if tok[0] is None:
            raise VLError("unexpected end of program", tok[2])
        self.i += 1
        return tok

    def expect(self, val):
        k, v, ln = self.next()
        if v != val:
            raise VLError(f"expected {val!r}, got {v!r}", ln)

    def word(self):
        k, v, ln = self.next()
        if k != "word":
            raise VLError(f"expected a name, got {v!r}", ln)
        return v

    def num(self):
        k, v, ln = self.next()
        if k == "time":
            return float(v[:-1])
        if k != "num":
            raise VLError(f"expected a number, got {v!r}", ln)
        return float(v)

    def point(self):
        if self.peek()[1] == "(":
            self.expect("(")
            x = self.num()
            self.expect(",")
            y = self.num()
            self.expect(")")
            return (x, y)
        k, v, ln = self.next()
        if v in ("left", "right", "top", "bottom"):
            return v
        raise VLError(f"expected a point, got {v!r}", ln)

    def triple(self):
        self.expect("(")
        a = self.num(); self.expect(",")
        b = self.num(); self.expect(",")
        c = self.num(); self.expect(")")
        return (a, b, c)

    def size(self):
        k, v, ln = self.next()
        if k != "size":
            raise VLError(f"expected WxH, got {v!r}", ln)
        w, h = v.split("x")
        return float(w), float(h)

    def color(self):
        k, v, ln = self.next()
        if k == "color":
            return v
        if k == "word":
            if v not in self.scene.palette:
                raise VLError(f"colour {v!r} is not in the palette", ln)
            return self.scene.palette[v]
        raise VLError(f"expected a colour, got {v!r}", ln)

    def at_line_start(self):
        return self.i >= len(self.t) or self.t[self.i][2] != self.t[self.i - 1][2]

    # statements
    def parse(self) -> Scene:
        while self.i < len(self.t):
            k, v, ln = self.peek()
            if v == "palette":
                self.palette()
            elif v in KINDS:
                self.shape(register=True)
            elif v == "group":
                self.group()
            elif v == "repeat":
                self.repeat()
            elif v == "ease":
                self.ease_def()
            elif v == "anim":
                self.anim()
            elif v == "camera":
                self.camera()
            elif v == "cut":
                self.cut()
            elif k == "word" and self.peek(1)[1] in RELS:
                self.relation()
            else:
                raise VLError(f"unknown statement starting {v!r}", ln)
        self.validate()
        return self.scene

    def palette(self):
        self.next()
        self.expect("{")
        while self.peek()[1] != "}":
            name = self.word()
            k, v, ln = self.next()
            if k != "color":
                raise VLError(f"palette entry {name} needs a hex colour", ln)
            self.scene.palette[name] = v
        self.expect("}")

    def shape(self, register=True) -> Shape:
        _, kind, ln = self.next()
        name = self.word()
        s = Shape(kind, name, line=ln)
        while self.i < len(self.t) and self.peek()[2] == ln:
            k, v, _ = self.peek()
            if v == "at":
                self.next(); s.x, s.y = self.point()
            elif v == "size":
                self.next(); s.w, s.h = self.size()
            elif v == "depth":
                self.next(); s.depth = self.num()
            elif v == "turn":
                self.next(); s.turn = self.triple()
            elif v == "fill":
                self.next(); s.fill = self.color()
            elif v == "stroke":
                self.next(); s.stroke = self.color()
                if self.peek()[0] == "num" and self.peek()[2] == ln:
                    s.stroke_w = self.num()
            elif v == "opacity":
                self.next(); s.opacity = self.num()
            elif v == "texture":
                self.next(); s.texture = self.texture(ln)
            elif v == "state":
                self.next(); s.state = self.word()
            elif v == "says":
                self.next(); k2, v2, _ = self.next(); s.says = v2.strip('"')
            elif v == "value":
                self.next(); s.value = self.num()
            elif v == "conf":
                self.next(); s.conf = self.num()
            else:
                break
        if register:
            if name in self.scene.shapes:
                raise VLError(f"shape {name} defined twice", ln)
            self.scene.shapes[name] = s
            self.scene.order.append(name)
        return s

    def texture(self, ln):
        k, v, _ = self.next()
        args = [v]
        while self.i < len(self.t) and self.peek()[2] == ln and self.peek()[1] not in {
                "state", "says", "value", "conf", "fill", "stroke", "opacity", "at", "size", "depth", "turn"}:
            args.append(self.next()[1])
        return args

    def relation(self):
        a = self.word()
        _, rel, ln = self.next()
        b = self.word()
        r = Relation(a, rel, b, line=ln)
        while self.i < len(self.t) and self.peek()[2] == ln:
            v = self.peek()[1]
            if v == "gap":
                self.next(); r.gap = self.num()
            elif v == "!":
                self.next(); r.strict = True
            elif v == "conf":
                self.next(); r.conf = self.num()
            else:
                break
        self.scene.relations.append(r)

    def group(self):
        _, _, ln = self.next()
        name = self.word()
        if self.peek()[1] == "swarm":
            self.next()
            count = int(self.num())
            self.expect("at"); pt = self.point()
            self.expect("size"); w, h = self.size()
            density = None
            if self.peek()[1] == "density":
                self.next(); density = self.num()
            self.expect("{")
            proto = self.shape(register=False)
            self.expect("}")
            self.scene.swarms[name] = dict(count=count, x=pt[0], y=pt[1], w=w, h=h, density=density, proto=proto, line=ln)
            return
        self.expect("{")
        members = []
        while self.peek()[1] != "}":
            members.append(self.word())
        self.expect("}")
        self.scene.groups[name] = members

    def repeat(self):
        """Sugar: `repeat N step (dx, dy) { shape }` = N copies, copy k at the shape's position + k*(dx, dy),
        named NAME0..NAME{N-1}. Expanded at parse time, so the renderer and checker see ordinary shapes."""
        _, _, ln = self.next()
        n = int(self.num()); self.expect("step"); dx, dy = self.point(); self.expect("{")
        proto = self.shape(register=False); self.expect("}")
        for k in range(n):
            s = Shape(**{**proto.__dict__, "name": f"{proto.name}{k}", "x": proto.x + k * dx, "y": proto.y + k * dy})
            if s.name in self.scene.shapes:
                raise VLError(f"shape {s.name} defined twice", ln)
            self.scene.shapes[s.name] = s; self.scene.order.append(s.name)

    def ease_def(self):
        _, _, ln = self.next()
        name = self.word()
        self.expect("=")
        if self.peek()[1] == "poly":
            self.next(); self.expect("(")
            a = self.num(); self.expect(","); b = self.num(); self.expect(")")
            self.scene.eases[name] = ("poly", a, b)
            return
        expr = []
        while self.peek()[1] != "from":
            expr.append(self.next()[1])
        self.expect("from")
        A = self.num(); self.expect("to"); B = self.num()
        self.scene.eases[name] = ("expr", " ".join(expr), A, B)
        ease_fn(self.scene, name)                      # compile now: fails if f is undefined on [A, B]

    def timing(self, obj):
        while self.peek()[1] != "{":
            k, v, ln = self.peek()
            if v == "at":
                self.next(); obj.at = self.num()
            elif k == "time":
                self.next(); obj.duration = float(v[:-1])
            elif k == "word":
                obj.ease = self.ease_name()
            else:
                raise VLError(f"unexpected {v!r} in timing", ln)

    def ease_name(self):
        _, v, ln = self.next()
        if v == "poly" or v == "spring":
            self.expect("("); a = self.num(); self.expect(","); b = self.num(); self.expect(")")
            return f"{v}({a},{b})"
        if v in EASES or v in self.scene.eases:
            return v
        raise VLError(f"unknown easing {v!r}", ln)

    def anim(self):
        _, _, ln = self.next()
        an = Anim(self.word(), line=ln)
        self.timing(an)
        self.expect("{")
        joiner = "then"
        while self.peek()[1] != "}":
            st = self.step()
            st.joiner = joiner
            an.steps.append(st)
            if self.peek()[1] in ("then", "with"):
                joiner = self.next()[1]
            else:
                joiner = "then"
        self.expect("}")
        if self.i < len(self.t) and self.peek()[1] == "loop" and self.peek()[2] == self.t[self.i - 1][2]:
            self.next(); an.loop = True
        self.scene.anims.append(an)

    def step(self) -> Step:
        _, act, ln = self.next()
        args = []
        if act == "move":
            mode = self.word()
            if mode == "along":
                self.expect("bezier")
                pts = [self.point()]
                while self.peek()[1] == "(":
                    pts.append(self.point())
                if (len(pts) - 1) % 3 != 0 or len(pts) < 4:
                    raise VLError("bezier needs 4 points, then 3 more per segment", ln)
                args = ["along", pts]
            elif mode in ("to", "from", "by"):          # by = relative and ADDITIVE, so 'with' composes axes (x run + y hop)
                args = [mode, self.point()]
            else:
                raise VLError(f"move {mode}?", ln)
        elif act == "fade":
            args = [self.word()]
        elif act in ("scale", "rotate", "depth", "wait"):
            args = [self.num()]
        elif act == "turn":
            args = [self.triple()]
        elif act == "morph":
            self.expect("to"); args = [self.word()]
        elif act == "state":
            args = [self.word()]
        elif act == "tint":
            self.expect("to"); args = [self.color()]
        elif act == "pose":
            j = self.word(); self.expect("to"); args = [j, self.num()]
        elif act == "wobble":
            args = [self.num(), self.num()]
        else:
            raise VLError(f"unknown action {act!r}", ln)
        st = Step(act, args)
        if act == "wait": st.duration = args[0]          # 'wait 0.09s' lasts 0.09 s (it used to default to 0.5 s)
        while self.peek()[1] not in ("then", "with", "}"):
            k, v, l2 = self.peek()
            if k == "time":
                self.next(); st.duration = float(v[:-1])
            elif k == "word":
                st.ease = self.ease_name()
            else:
                raise VLError(f"unexpected {v!r} after {act}", l2)
        return st

    def camera(self):
        _, _, ln = self.next()
        cam = Anim("__camera__", line=ln)
        self.timing(cam)
        self.expect("{")
        while self.peek()[1] != "}":
            _, v, l2 = self.next()
            if v == "pan":
                self.expect("("); dx = self.num(); self.expect(","); dy = self.num(); self.expect(")")
                cam.steps.append(Step("pan", [dx, dy]))
            elif v == "zoom":
                cam.steps.append(Step("zoom", [self.num()]))
            elif v == "shake":
                cam.steps.append(Step("shake", [self.num(), self.num()]))
            else:
                raise VLError(f"camera takes pan/zoom/shake, got {v!r}", l2)
        self.expect("}")
        self.scene.cameras.append(cam)

    def cut(self):
        _, _, ln = self.next()
        c = {"at": 0.0, "to": None, "line": ln}
        while self.i < len(self.t) and self.peek()[2] == ln:
            v = self.next()[1]
            if v == "at":
                c["at"] = self.num()
            elif v == "to":
                c["to"] = self.word()
        self.scene.cuts.append(c)

    def validate(self):
        names = set(self.scene.shapes) | set(self.scene.groups) | set(self.scene.swarms)
        for r in self.scene.relations:
            for n in (r.a, r.b):
                if n not in names:
                    raise VLError(f"relation names unknown shape {n!r}", r.line)
        for g, ms in self.scene.groups.items():
            for m in ms:
                if m not in names:
                    raise VLError(f"group {g} names unknown shape {m!r}")


def parse(text: str) -> Scene:
    return Parser(text).parse()


# ---------------------------------------------------------------- easing
SAFE = {"sin": math.sin, "cos": math.cos, "exp": math.exp, "log": math.log, "sqrt": math.sqrt, "abs": abs, "pi": math.pi}


def ease_fn(scene, name):
    if name in (None, "linear"):
        return lambda t: t
    if name == "ease-in":
        return lambda t: t * t
    if name == "ease-out":
        return lambda t: 1 - (1 - t) ** 2
    if name == "ease-in-out":
        return lambda t: 3 * t * t - 2 * t ** 3
    if name == "back":
        return lambda t: t * t * (2.70158 * t - 1.70158)
    if name == "bounce":
        return lambda t: 1 - abs(math.cos(t * math.pi * 2.5)) * (1 - t)
    m = re.match(r"(poly|spring)\(([-\d.]+),([-\d.]+)\)", name)
    if m:
        a, b = float(m.group(2)), float(m.group(3))
        if m.group(1) == "poly":
            return lambda t: a * t + b * t * t + (1 - a - b) * t ** 3
        k, c = a, b
        return lambda t: 1 - math.exp(-c * t * 10) * math.cos(k * t)
    d = scene.eases[name]
    if d[0] == "poly":
        a, b = d[1], d[2]
        return lambda t: a * t + b * t * t + (1 - a - b) * t ** 3
    _, expr, A, B = d
    code = expr.replace("^", "**")
    f = lambda x: eval(code, {"__builtins__": {}}, dict(SAFE, x=x))  # noqa: E731  (VL expressions only)
    xs = np.linspace(A, B, 201)
    try:
        ys = np.array([float(f(x)) for x in xs])
    except Exception as e:  # undefined anywhere on [A, B] -> compile error (doc)
        raise VLError(f"ease {name}: f undefined on [{A}, {B}] ({e})")
    if not np.all(np.isfinite(ys)):
        raise VLError(f"ease {name}: f is infinite on [{A}, {B}]")
    fA, fB = ys[0], ys[-1]
    swing = np.max(np.abs(ys - fA)) or 1.0
    if abs(fB - fA) > 1e-3 * swing:                     # a net change; a near-zero end (e.g. |sin| to ~3pi) is out-and-back
        return lambda t: (f(A + (B - A) * t) - fA) / (fB - fA)
    m = np.max(np.abs(ys - fA)) or 1.0                   # out-and-back
    return lambda t: (f(A + (B - A) * t) - fA) / m


# ---------------------------------------------------------------- time
def state_at(scene: Scene, t: float) -> dict:
    """Shape boxes/fills/opacity at time t (moves, fades, scales, tints, bezier paths; camera pan)."""
    st = {n: dict(x=s.x, y=s.y, w=s.w, h=s.h, fill=s.fill, opacity=s.opacity, state=s.state)
          for n, s in scene.shapes.items()}
    for an in scene.anims:
        if an.target not in st:
            continue
        cur = st[an.target]
        clock = an.at
        seg_start = clock
        for st_i in an.steps:
            dur = st_i.duration if st_i.duration is not None else (an.duration or 0.5)
            start = seg_start if st_i.joiner == "with" else clock
            if st_i.joiner != "with":
                seg_start = clock
                start = clock
            span = max(dur, 1e-9)
            local = t - start
            if an.loop and an.steps:
                pass
            if local <= 0:
                frac = 0.0
            else:
                frac = min(local / span, 1.0)
            e = ease_fn(scene, st_i.ease or an.ease)(frac) if local > 0 else 0.0
            # a step that has not started leaves the shape alone, except those whose START state differs from the
            # shape's declared state (fade in = invisible until then, move from = waiting at the start point)
            if local > 0 or (st_i.action == "fade" and st_i.args[0] == "in") or (st_i.action == "move" and st_i.args[0] == "from"):
                _apply(cur, st_i, e)
            clock = max(clock, start + dur)
    cam = [0.0, 0.0]
    for c in scene.cameras:
        dur = c.duration or 0.5
        frac = min(max((t - c.at) / max(dur, 1e-9), 0.0), 1.0)
        e = ease_fn(scene, c.ease)(frac)
        for s in c.steps:
            if s.action == "pan":
                cam[0] += s.args[0] * e
                cam[1] += s.args[1] * e
    for n in st:
        st[n]["x"] += cam[0]
        st[n]["y"] += cam[1]
    return st


def _apply(cur, step, e):
    a = step.action
    if a == "move":
        if step.args[0] == "along":
            pts = step.args[1]
            nseg = (len(pts) - 1) // 3
            u = e * nseg
            k = min(int(u), nseg - 1)
            u -= k
            p0, p1, p2, p3 = pts[3 * k:3 * k + 4]
            bx = (1 - u) ** 3 * p0[0] + 3 * (1 - u) ** 2 * u * p1[0] + 3 * (1 - u) * u * u * p2[0] + u ** 3 * p3[0]
            by = (1 - u) ** 3 * p0[1] + 3 * (1 - u) ** 2 * u * p1[1] + 3 * (1 - u) * u * u * p2[1] + u ** 3 * p3[1]
            if e > 0:
                cur["x"], cur["y"] = bx, by
            return
        if step.args[0] == "by":                       # additive: progress since last frame of this step only
            dx, dy = step.args[1]; prev = cur.setdefault("_by_done", {}).get(id(step), 0.0)
            cur["x"] += dx * (e - prev); cur["y"] += dy * (e - prev); cur["_by_done"][id(step)] = e
            return
        tgt = step.args[1]
        if isinstance(tgt, str):
            tgt = {"left": (-cur["w"] - 100, cur["y"]), "right": (2000, cur["y"]),
                   "top": (cur["x"], -cur["h"] - 100), "bottom": (cur["x"], 2000)}[tgt]
        if step.args[0] == "to":
            if "_from" not in step.__dict__:
                step.__dict__["_from"] = None
            x0, y0 = cur.get("_bx", cur["x"]), cur.get("_by", cur["y"])
            cur["x"] = x0 + (tgt[0] - x0) * e
            cur["y"] = y0 + (tgt[1] - y0) * e
        else:
            cur["x"] = tgt[0] + (cur["x"] - tgt[0]) * e
            cur["y"] = tgt[1] + (cur["y"] - tgt[1]) * e
    elif a == "fade":
        cur["opacity"] = e if step.args[0] == "in" else 1 - e
    elif a == "scale":
        k = 1 + (step.args[0] - 1) * e
        cx, cy = cur["x"] + cur["w"] / 2, cur["y"] + cur["h"] / 2
        cur["w"] *= k; cur["h"] *= k
        cur["x"], cur["y"] = cx - cur["w"] / 2, cy - cur["h"] / 2
    elif a == "tint" and e >= 1:
        cur["fill"] = step.args[0]
    elif a == "state" and e > 0:
        cur["state"] = step.args[0]


# ---------------------------------------------------------------- rendering
def _rgba(c, default=(128, 128, 128, 255), opacity=1.0):
    if not c:
        r, g, b, a = default
    else:
        c = c.lstrip("#")
        r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
        a = int(c[6:8], 16) if len(c) == 8 else 255
    return (r, g, b, int(a * opacity))


def _texture_fill(img, s, box):
    tex = s.texture
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    if x1 <= x0 or y1 <= y0:
        return False
    W, H = x1 - x0, y1 - y0
    kind = tex[0]
    try:
        if kind == "checker":
            size = float(tex[1]); c1 = _rgba(tex[2]); c2 = _rgba(tex[3])
            yy, xx = np.mgrid[0:H, 0:W]
            m = ((xx // max(size, 1)).astype(int) + (yy // max(size, 1)).astype(int)) % 2 == 0
        elif kind == "stripes":
            ang = math.radians(float(tex[1])); width = float(tex[2]); c1 = _rgba(tex[3]); c2 = _rgba(tex[4])
            yy, xx = np.mgrid[0:H, 0:W]
            m = ((xx * math.cos(ang) + yy * math.sin(ang)) // max(width, 1)).astype(int) % 2 == 0
        elif kind == "gradient":
            yy, xx = np.mgrid[0:H, 0:W].astype(float)
            if tex[1] == "radial":
                c1, c2 = _rgba(tex[2]), _rgba(tex[3])
                u = np.hypot((xx - W / 2) / max(W / 2, 1), (yy - H / 2) / max(H / 2, 1)).clip(0, 1)
            else:                                        # linear ANGLE: 0 = left->right, 90 = top->bottom
                ang = math.radians(float(tex[2])); c1, c2 = _rgba(tex[3]), _rgba(tex[4])
                p = xx * math.cos(ang) + yy * math.sin(ang)
                u = (p - p.min()) / max(p.max() - p.min(), 1e-9)
            arr = (np.array(c1, float) * (1 - u[..., None]) + np.array(c2, float) * u[..., None]).astype(np.uint8)
            tile = Image.fromarray(arr, "RGBA"); img.paste(tile, (x0, y0), tile)
            return True
        else:
            return False
    except (IndexError, ValueError):
        return False
    arr = np.where(m[..., None], np.array(c1, np.uint8), np.array(c2, np.uint8))
    tile = Image.fromarray(arr, "RGBA"); img.paste(tile, (x0, y0), tile)
    return True


def render(scene: Scene, size=(480, 300), t: float = 0.0, background=(0, 0, 0, 255), scale: float = 1.0) -> Image.Image:
    """Raster render (PIL). Draw order = declaration order (later on top)."""
    img = Image.new("RGB", size, background[:3])          # RGB canvas + RGBA draw = alpha actually blends
    dr = ImageDraw.Draw(img, "RGBA")
    st = state_at(scene, t)
    for n in scene.order:
        s, cur = scene.shapes[n], st[n]
        bx0, bx1 = sorted((cur["x"] * scale, (cur["x"] + cur["w"]) * scale))
        by0, by1 = sorted((cur["y"] * scale, (cur["y"] + cur["h"]) * scale))
        box = [bx0, by0, bx1, by1]                       # corners normalised: negative/flipped sizes never crash
        if s.kind != "line" and (bx1 - bx0 < 0.5 or by1 - by0 < 0.5):
            continue
        fill = _rgba(cur["fill"], opacity=cur["opacity"])
        outline = _rgba(s.stroke, opacity=cur["opacity"]) if s.stroke else None
        wid = max(1, int(round(s.stroke_w * scale)))
        if s.kind in ("box", "region", "text", "shadow"):
            if s.texture and _texture_fill(img, s, box):
                if outline:
                    dr.rectangle(box, outline=outline, width=wid)
            else:
                dr.rectangle(box, fill=fill, outline=outline, width=wid if outline else 0)
        elif s.kind == "circle":
            dr.ellipse(box, fill=fill, outline=outline, width=wid if outline else 0)
        elif s.kind == "poly":
            x0, y0, x1, y1 = box
            pts = [((x0 + x1) / 2, y0), (x1, y1), (x0, y1)]       # spike
            if s.state and s.state.startswith("down"):
                pts = [(x0, y0), (x1, y0), ((x0 + x1) / 2, y1)]
            dr.polygon(pts, fill=fill, outline=outline)
        elif s.kind == "line":
            # a line keeps its direction: from (x, y) to (x + w, y + h); negative w or h = rising/leftward
            x0, y0 = cur["x"] * scale, cur["y"] * scale
            dr.line([(x0, y0), (x0 + cur["w"] * scale, y0 + cur["h"] * scale)], fill=outline or fill, width=wid)
    for name, sw in scene.swarms.items():
        rng = np.random.default_rng(abs(hash(name)) % (2 ** 32))
        p = sw["proto"]
        for _ in range(sw["count"]):
            cx = sw["x"] + rng.random() * sw["w"]
            cy = sw["y"] + rng.random() * sw["h"]
            b = [cx * scale, cy * scale, (cx + p.w) * scale, (cy + p.h) * scale]
            dr.rectangle(b, fill=_rgba(p.fill))
    return img


def to_svg(scene: Scene, size=(480, 300), t: float = 0.0) -> str:
    st = state_at(scene, t)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}" viewBox="0 0 {size[0]} {size[1]}">']
    for n in scene.order:
        s, c = scene.shapes[n], st[n]
        fill = c["fill"] or "#808080"
        stroke = f' stroke="{s.stroke}" stroke-width="{s.stroke_w}"' if s.stroke else ""
        op = f' opacity="{c["opacity"]:.3g}"' if c["opacity"] != 1 else ""
        if s.kind == "circle":
            out.append(f'<ellipse id="{n}" cx="{c["x"]+c["w"]/2:.1f}" cy="{c["y"]+c["h"]/2:.1f}" rx="{c["w"]/2:.1f}" ry="{c["h"]/2:.1f}" fill="{fill}"{stroke}{op}/>')
        elif s.kind == "line":
            out.append(f'<line id="{n}" x1="{c["x"]:.1f}" y1="{c["y"]:.1f}" x2="{c["x"]+c["w"]:.1f}" y2="{c["y"]+c["h"]:.1f}" stroke="{s.stroke or fill}" stroke-width="{s.stroke_w if s.stroke else 1}"{op}/>')
        elif s.kind == "poly":
            x0, y0, x1, y1 = c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"]
            out.append(f'<polygon id="{n}" points="{(x0+x1)/2:.1f},{y0:.1f} {x1:.1f},{y1:.1f} {x0:.1f},{y1:.1f}" fill="{fill}"{stroke}{op}/>')
        else:
            out.append(f'<rect id="{n}" x="{c["x"]:.1f}" y="{c["y"]:.1f}" width="{c["w"]:.1f}" height="{c["h"]:.1f}" fill="{fill}"{stroke}{op}/>')
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- rule checker
def check(scene: Scene, t: float = 0.0, align_tol: float = 1.0) -> list:
    """Violations as (severity, message). Strict relations that fail are errors; soft ones warnings."""
    st = state_at(scene, t)
    out = []

    def bx(n):
        c = st[n]
        return c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"]

    for r in scene.relations:
        if r.a not in st or r.b not in st:
            continue
        a, b = bx(r.a), bx(r.b)
        gap = r.gap
        ok, why = True, ""
        if r.rel == "above":
            d = b[1] - a[3]
            ok = d >= -0.5 and (gap is None or abs(d - gap) <= align_tol)
            why = f"bottom of {r.a} is {d:+.1f} px from top of {r.b}"
        elif r.rel == "below":
            d = a[1] - b[3]
            ok = d >= -0.5 and (gap is None or abs(d - gap) <= align_tol)
            why = f"top of {r.a} is {d:+.1f} px from bottom of {r.b}"
        elif r.rel == "left-of":
            d = b[0] - a[2]
            ok = d >= -0.5 and (gap is None or abs(d - gap) <= align_tol)
            why = f"gap {d:+.1f} px"
        elif r.rel == "right-of":
            d = a[0] - b[2]
            ok = d >= -0.5 and (gap is None or abs(d - gap) <= align_tol)
            why = f"gap {d:+.1f} px"
        elif r.rel == "inside":
            ok = a[0] >= b[0] - 0.5 and a[1] >= b[1] - 0.5 and a[2] <= b[2] + 0.5 and a[3] <= b[3] + 0.5
            why = f"{r.a} leaves {r.b}"
        elif r.rel == "align-x":
            d = abs((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2)
            ok = d <= align_tol
            why = f"centres {d:.1f} px apart in x"
        elif r.rel == "align-y":
            d = abs((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2)
            ok = d <= align_tol
            why = f"centres {d:.1f} px apart in y"
        elif r.rel in ("touches", "overlaps"):
            ix = min(a[2], b[2]) - max(a[0], b[0])
            iy = min(a[3], b[3]) - max(a[1], b[1])
            ok = (ix >= -0.5 and iy >= -0.5) if r.rel == "touches" else (ix > 0 and iy > 0)
            why = f"intersection {ix:.1f} x {iy:.1f}"
        if not ok:
            out.append(("error" if r.strict else "warning", f"line {r.line}: {r.a} {r.rel} {r.b} fails: {why}"))
    return out


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / union) if union else 1.0
