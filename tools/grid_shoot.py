#!/usr/bin/env python3
"""Photograph an area of a board as a grid of overlapping tiles.

Talks to a GRBL controller over serial and to the camera through python-gphoto2. Only one
program can own the serial port, so disconnect your G-code sender first.

The machine's current XY position (or --start X Y) is one corner of the area, and --dx/--dy
give the opposite corner in mm, signed (e.g. --dx 250 --dy -95). Tile centres run from
corner to corner.

Motion: only `G53 G0/G1` moves in machine coordinates. XY moves happen at the Z the machine
was at when the command started (the focus height). Z moves only with --stack, only upward
from that height, and returns to it before the next XY move. The script never clears an
alarm and stops on any error. Ctrl-C sends a feed hold (`!`).

  grid_shoot.py status                          position and state, no motion
  grid_shoot.py calibrate [--dist 3]            measure mm -> pixel mapping, write calib.json
  grid_shoot.py plan  --dx 250 --dy -95         print the grid, no motion
  grid_shoot.py trace --dx 250 --dy -95         drive the outline slowly, no photos
  grid_shoot.py edge  --at X Y --dir x+         step from the bed toward the board, report its edge
  grid_shoot.py find                            from anywhere over the board: find all four edges
  grid_shoot.py shoot --dx 250 --dy -95 --out DIR [--stack 0,0.75,1.5] [--only r07_c05,...]
  grid_shoot.py map   --dx 250 --dy -95 --out DIR --z0 Z [--top 16] [--lens-gap MM]
                                                live-view focus sweeps: what is sharp at which height
  grid_shoot.py shoot --dx 250 --dy -95 --out DIR --stack-plan plan.json
                                                per-tile stacks from stackplan.py

With --stack-plan, and during map, Z can also come back down to z0 at the next position, and
XY moves happen at the height the last stack ended on, right beside tall parts. Both rely on
the rig making it physically impossible for Z to reach the board (README step 0). A measured
--lens-gap (front of the lens to the plane in focus) adds a software check on top.
"""
import argparse, json, math, os, re, signal, sys, time

import serial

BAUD = 115200


# ---------------------------------------------------------------- machine
def other_holders(port):
    """Processes (other than this one) that have the port open. Some senders (CNCjs, for
    one) don't lock the port, so an exclusive open alone would not notice them."""
    real, me, found = os.path.realpath(port), os.getpid(), []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == me:
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
            if any(os.path.realpath(f"/proc/{pid}/fd/{fd}") == real for fd in fds):
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
                found.append(f"pid {pid}: {cmd.decode(errors='replace')[:100]}")
        except OSError:
            continue
    return found


class Grbl:
    STATUS = re.compile(rb"<([A-Za-z]+)[^|>]*\|MPos:(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)")

    def __init__(self, port):
        holders = other_holders(port)
        if holders:
            sys.exit(f"{port} is open in another program. Disconnect it there first:\n  "
                     + "\n  ".join(holders))
        self.s = serial.Serial(port, BAUD, timeout=0.1, exclusive=True)
        time.sleep(0.3)
        self.s.reset_input_buffer()
        signal.signal(signal.SIGTERM, self._hold)
        signal.signal(signal.SIGINT, self._hold)

    def _read(self):
        try:
            return self.s.read(256)
        except serial.SerialException:      # CH340 sometimes reports ready with no data
            time.sleep(0.02)
            return b""

    def _hold(self, *_):
        self.s.write(b"!")
        sys.exit("\nFeed hold sent. Resume (~) or reset from your G-code sender.")

    def status(self):
        """-> (state, x, y, z) in machine coordinates."""
        self.s.reset_input_buffer()
        self.s.write(b"?")
        buf, end = b"", time.time() + 2
        while time.time() < end:
            buf += self._read()
            m = self.STATUS.search(buf)
            if m:
                return (m.group(1).decode(), *map(float, m.group(2, 3, 4)))
        raise TimeoutError(f"no status report from the controller: {buf!r}")

    def send(self, line, timeout=10):
        """Send one line, wait for its ok (= queued, not finished)."""
        self.s.reset_input_buffer()                  # drop stale oks / messages
        self.s.write(line.encode() + b"\n")
        buf, end = b"", time.time() + timeout
        while time.time() < end:
            buf += self._read()
            if b"ok" in buf:
                return
            if b"error" in buf or b"ALARM" in buf:
                raise RuntimeError(f"{line!r} -> {buf.decode(errors='replace').strip()}")
        raise TimeoutError(f"{line!r}: no ok after {timeout}s")

    def move(self, x=None, y=None, z=None, feed=None):
        """Absolute machine-coordinate move of the given axes (rapid, or G1 at `feed`).
        Returns the reported (x, y, z) once the machine is Idle at the target."""
        target = {k: v for k, v in (("X", x), ("Y", y), ("Z", z)) if v is not None}
        how = f"G1 F{feed:.0f}" if feed else "G0"
        self.send(f"G53 {how} " + " ".join(f"{k}{v:.3f}" for k, v in target.items()))
        # Poll until Idle *at the target*. Some GRBL ports (e.g. "Grbl for ARM32") answer
        # ok to a G4 dwell while still moving, so neither ok nor a bare Idle proves arrival.
        end, idle_off_target = time.time() + 180, None
        while time.time() < end:
            state, *pos = self.status()
            now = dict(zip("XYZ", pos))
            if state not in ("Idle", "Run", "Jog"):
                raise RuntimeError(f"moving to {target}: {state} at {now}")
            if state == "Idle":
                if all(abs(now[k] - v) <= 0.01 for k, v in target.items()):
                    return tuple(pos)
                idle_off_target = idle_off_target or time.time()
                if time.time() - idle_off_target > 3:     # never started, or stopped short
                    raise RuntimeError(f"Idle at {now}, not at target {target}")
            else:
                idle_off_target = None
            time.sleep(0.1)
        raise TimeoutError(f"move to {target} not finished after 180 s")

    def move_xy(self, x, y, feed=None):
        return self.move(x=x, y=y, feed=feed)[:2]

    def ready(self):
        state, x, y, z = self.status()
        if state != "Idle":
            sys.exit(f"Controller is {state}, not Idle. Clear it from your G-code sender first.")
        return x, y, z


# ---------------------------------------------------------------- camera
class Camera:
    """One gphoto2 session for the whole run. Shoots large JPEG only while open and
    restores the previous image format on close. Config names are Canon EOS ones."""

    def __init__(self):
        import gphoto2 as gp
        self.gp = gp
        self.cam = gp.Camera()
        self.cam.init()
        self.prev_format = self.get("imageformat")
        self.set(imageformat="L", capturetarget="Memory card")

    def get(self, key):
        return self.cam.get_config().get_child_by_name(key).get_value()

    def set(self, **kv):
        cfg = self.cam.get_config()
        for k, v in kv.items():
            cfg.get_child_by_name(k).set_value(v)
        self.cam.set_config(cfg)

    def live_view(self, on):
        self.set(viewfinder=1 if on else 0)
        self.drain(1500 if on else 300)

    def drain(self, ms=300):
        """Consume camera events for a while, so none pile up between captures."""
        end = time.time() + ms / 1000
        while time.time() < end:
            self.cam.wait_for_event(100)

    def capture(self, dest):
        for attempt in (1, 2):
            try:
                p = self.cam.capture(self.gp.GP_CAPTURE_IMAGE)
                self.cam.file_get(p.folder, p.name, self.gp.GP_FILE_TYPE_NORMAL).save(dest)
                self.drain()
                return
            except self.gp.GPhoto2Error as e:
                if attempt == 2:
                    raise
                print(f"  capture failed ({e}), retrying", flush=True)
                time.sleep(3)

    def close(self):
        try:
            self.live_view(False)
            self.set(imageformat=self.prev_format)
        finally:
            self.cam.exit()


# ---------------------------------------------------------------- image maths
def load_gray(path, scale=4):
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("L")
    im = im.resize((im.width // scale, im.height // scale))
    a = np.asarray(im, dtype=np.float32)
    a -= a.mean()
    return a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))


def shift(a, b):
    """(dx, dy) in pixels such that b is a moved by (dx, dy)."""
    import numpy as np
    R = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    r = np.fft.ifft2(R / (np.abs(R) + 1e-9)).real
    py, px = np.unravel_index(np.argmax(r), r.shape)
    if py > r.shape[0] // 2: py -= r.shape[0]
    if px > r.shape[1] // 2: px -= r.shape[1]
    return float(px), float(py), float(r.max() / (r.std() + 1e-9))


# ---------------------------------------------------------------- grid
def fov_mm(M, size):
    """Field of view along machine X and Y, from the mm -> px matrix and image size."""
    out = []
    for axis in (0, 1):
        vx, vy = abs(M[0][axis]), abs(M[1][axis])      # px per mm of this machine axis
        lim = [s / v for s, v in ((size[0], vx), (size[1], vy)) if v > 1]
        out.append(min(lim))
    return out


def grid(x0, y0, dx, dy, step_x, step_y):
    nx = max(1, math.ceil(abs(dx) / step_x - 1e-9) + 1)
    ny = max(1, math.ceil(abs(dy) / step_y - 1e-9) + 1)
    xs = [x0 + dx * i / (nx - 1) if nx > 1 else x0 for i in range(nx)]
    ys = [y0 + dy * j / (ny - 1) if ny > 1 else y0 for j in range(ny)]
    tiles = []
    for j, y in enumerate(ys):                         # serpentine: fewer long moves
        cols = range(nx) if j % 2 == 0 else reversed(range(nx))
        tiles += [(j, i, xs[i], y) for i in cols]
    return nx, ny, tiles


def load_plan(args, x0, y0):
    if not os.path.exists(args.calib):
        sys.exit(f"No {args.calib} yet: run `grid_shoot.py calibrate` first.")
    calib = json.load(open(args.calib))
    M = calib["px_per_mm"]
    fx, fy = fov_mm(M, calib.get("image_size", [6000, 4000]))
    sx, sy = fx * (1 - args.overlap), fy * (1 - args.overlap)
    nx, ny, tiles = grid(x0, y0, args.dx, args.dy, sx, sy)
    print(f"field of view {fx:.1f} x {fy:.1f} mm, step {sx:.1f} x {sy:.1f} mm "
          f"({args.overlap:.0%} overlap)")
    print(f"grid {nx} x {ny} = {len(tiles)} photos; X {x0:.2f} -> {x0 + args.dx:.2f}, "
          f"Y {y0:.2f} -> {y0 + args.dy:.2f} (machine coordinates)")
    return M, (fx, fy), nx, ny, tiles


# ---------------------------------------------------------------- commands
def cmd_status(args):
    print("state %s  MPos X%.3f Y%.3f Z%.3f" % Grbl(args.port).status())


def cmd_calibrate(args):
    from PIL import Image
    g = Grbl(args.port)
    x0, y0, _ = g.ready()
    cam = Camera()
    d = args.dist
    folder = os.path.dirname(os.path.abspath(args.calib))
    paths = {k: os.path.join(folder, f"calib_{k}.jpg") for k in ("0", "x", "y")}
    try:
        cam.live_view(True)
        for key, (x, y) in (("0", (x0, y0)), ("x", (x0 + d, y0)), ("y", (x0, y0 + d))):
            g.move_xy(x, y)
            time.sleep(args.settle)
            cam.capture(paths[key])
        g.move_xy(x0, y0)
    finally:
        cam.close()
    a = load_gray(paths["0"])
    sx = shift(a, load_gray(paths["x"]))
    sy = shift(a, load_gray(paths["y"]))
    s = 4                                              # load_gray downscale
    M = [[sx[0] * s / d, sy[0] * s / d], [sx[1] * s / d, sy[1] * s / d]]
    size = list(Image.open(paths["0"]).size)
    json.dump({"px_per_mm": M, "image_size": size, "dist_mm": d, "peak": [sx[2], sy[2]],
               "when": time.strftime("%Y-%m-%d %H:%M")}, open(args.calib, "w"), indent=1)
    print(f"+{d} mm X moves the image by ({M[0][0]*d:+.0f}, {M[1][0]*d:+.0f}) px "
          f"(match quality {sx[2]:.0f})")
    print(f"+{d} mm Y moves the image by ({M[0][1]*d:+.0f}, {M[1][1]*d:+.0f}) px "
          f"(match quality {sy[2]:.0f})")
    fx, fy = fov_mm(M, size)
    scale = (math.hypot(M[0][0], M[1][0]) + math.hypot(M[0][1], M[1][1])) / 2
    print(f"field of view along machine X {fx:.2f} mm, along Y {fy:.2f} mm; "
          f"{scale:.0f} px/mm ({1000 / scale:.1f} um per pixel)")
    if min(sx[2], sy[2]) < 10:
        print("WARNING: weak match. Put more board detail in view and calibrate again.")


def start_corner(g, args):
    """Grid corner: --start X Y if given, else where the machine is now."""
    x, y, z = g.ready()
    return (args.start[0], args.start[1], z) if args.start else (x, y, z)


def cmd_plan(args):
    x0, y0, _ = start_corner(Grbl(args.port), args)
    *_, tiles = load_plan(args, x0, y0)
    per = args.settle + 2.5 + args.est_exposure
    print(f"estimated time ~{len(tiles) * per / 60:.0f} min "
          f"({per:.1f} s per photo + moves)")


def cmd_trace(args):
    g = Grbl(args.port)
    x0, y0, _ = start_corner(g, args)
    for x, y in ((x0, y0), (x0 + args.dx, y0), (x0 + args.dx, y0 + args.dy), (x0, y0 + args.dy), (x0, y0)):
        print(f"-> X{x:.2f} Y{y:.2f}", flush=True)
        g.move_xy(x, y, feed=args.feed)
        time.sleep(1)
    print("trace done, back at the start")


def live_frame(cam):
    """One fresh live-view frame as an RGB PIL image.

    After a pause the camera hands out queued frames first: on a Canon 200D the first two
    grabs after a move still showed the old position. So drop five, keep the sixth."""
    import io
    from PIL import Image
    im, good = None, 0
    for _ in range(12):
        try:
            cf = cam.cam.capture_preview()   # keep cf alive: the data points into it
            data = bytes(cf.get_data_and_size())
            im = Image.open(io.BytesIO(data)).convert("RGB")
            good += 1
            if good == 6:
                break
        except Exception:
            time.sleep(0.2)
    if im is None:
        raise RuntimeError("no usable live-view frame from the camera")
    return im


def frame_contrast(cam):
    """Std-dev and mean of the centre of a live-view frame (~1.5 mm square).
    Board (black mask, white print, parts) scores ~60, the plain bed ~8."""
    from PIL import ImageStat
    im = live_frame(cam).convert("L")
    w, h = im.size
    st = ImageStat.Stat(im.crop((w // 2 - 30, h // 2 - 30, w // 2 + 30, h // 2 + 30)))
    return st.stddev[0], st.mean[0]


def cmd_edge(args):
    """Start on the bed, step toward the board, stop at the first frame that shows board."""
    g = Grbl(args.port)
    g.ready()
    axis, sign = args.dir[0], (1 if args.dir[1] == "+" else -1)
    x, y = args.at
    g.move_xy(x, y, feed=args.feed)
    cam = Camera()
    try:
        cam.live_view(True)
        std0, mean0 = frame_contrast(cam)
        print(f"start X{x:.1f} Y{y:.1f}: contrast {std0:.0f} mean {mean0:.0f}", flush=True)
        if std0 > args.threshold:
            sys.exit("The start point already looks like board; start further out.")
        for _ in range(int(args.max / args.step)):
            if axis == "x": x += sign * args.step
            else: y += sign * args.step
            g.move_xy(x, y, feed=args.feed)
            time.sleep(0.4)
            std, mean = frame_contrast(cam)
            board = std > args.threshold      # brightness alone is fooled by shadows
            print(f"X{x:.1f} Y{y:.1f}: contrast {std:.0f} mean {mean:.0f}"
                  f"{'  <- board' if board else ''}", flush=True)
            if board:
                print(f"EDGE: board edge at {axis.upper()} ~{x if axis == 'x' else y:.1f} "
                      f"(+/- {args.step / 2:.0f} mm)")
                return
        print(f"no board found within {args.max} mm")
    finally:
        cam.close()


# ---------------------------------------------------------------- finding the board
BLOCK = 4          # classify the live-view frame in 4x4-pixel blocks


def block_features(im):
    """Per 4x4 block of a live-view frame: brightness (0-255), saturation (0-1) and fine
    texture (mean deviation from a 2 px blur)."""
    import numpy as np
    from PIL import ImageFilter
    g = im.convert("L")
    a = np.asarray(im, np.float32)
    lum = np.asarray(g, np.float32)
    tex = np.abs(lum - np.asarray(g.filter(ImageFilter.GaussianBlur(2)), np.float32))
    sat = (a.max(2) - a.min(2)) / (a.max(2) + 1)

    def blocks(x):
        h, w = x.shape[0] // BLOCK * BLOCK, x.shape[1] // BLOCK * BLOCK
        return x[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean((1, 3))
    return blocks(lum), blocks(sat), blocks(tex)


def board_evidence(im, tex_min=3.0):
    """Blocks that are clearly board: in focus, so full of fine detail (mask grain, print,
    parts, gold fingers: texture 3-27). Whatever lies beyond the edge is the bed, below
    the board and blurred (texture < 1). Colour alone is not proof: a blurred reflection of
    gold fingers is just as saturated as the fingers."""
    _, _, tex = block_features(im)
    return tex > tex_min


def bed_mask(im, lum_min=75, sat_max=0.11, tex_max=3.0):
    """Blocks that look like a bare aluminium bed: bright enough, grey (unsaturated) and
    smooth (the bed is plain and also out of focus, below the board). Solder mask is dark
    and slightly tinted, gold and copper are saturated, print and parts are full of edges.
    Measured in Canon 200D live view: bed lum 81-130 or more (less in shadow), sat 5-13 %,
    texture 0-2; black solder mask median lum 54, sat 13 %, texture 9; PCIe gold fingers
    sat 15-65 %. White labels and thick print can pass too; cmd_find confirms candidates
    by looking past them."""
    import numpy as np
    lum, sat, tex = block_features(im)
    m = (lum > lum_min) & (sat < sat_max) & (tex < tex_max)
    # opening: erode then dilate, so thin bright print can't pass as bed
    for op in (np.logical_and, np.logical_or):
        out = m.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                out = op(out, np.roll(np.roll(m, dy, 0), dx, 1))
        m = out
    return m


def label_regions(mask):
    """4-connected components of a boolean array (small arrays; no scipy needed)."""
    import numpy as np
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    h, w = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return lab


def frame_geometry(im, M, calib_width, axis, sign):
    """Bed mask of a live-view frame plus, per block, its distance `s` towards the far side
    of the walk and `t` across it (in blocks), and the blocks-per-mm along the walk."""
    import numpy as np
    m = bed_mask(im)
    h, w = m.shape
    scale = im.width / calib_width / BLOCK                 # calibration px -> mask blocks
    col = 0 if axis == "x" else 1
    v = -sign * np.array([M[0][col], M[1][col]]) * scale   # image direction of "further on"
    px_per_mm = float(np.linalg.norm(v))
    u = v / px_per_mm
    yy, xx = np.mgrid[0:h, 0:w]
    s = (xx - w / 2) * u[0] + (yy - h / 2) * u[1]
    t = -(xx - w / 2) * u[1] + (yy - h / 2) * u[0]
    return m, s, t, px_per_mm


def clear_beyond(im, M, calib_width, axis, sign, offset_mm, gap_mm=1.0):
    """Fraction of the frame beyond `offset_mm` (+ a small gap) with no board in it, i.e.
    no in-focus detail. The bed is below the board and blurred, even where it is dark
    (in shadow past an overhanging connector); a label or logo has textured board behind."""
    _, s, _, px_per_mm = frame_geometry(im, M, calib_width, axis, sign)
    region = s > (offset_mm + gap_mm) * px_per_mm
    return float((~board_evidence(im))[region].mean()) if region.any() else 0.0


def edge_in_frame(im, M, calib_width, axis, sign, strips=8):
    """Where the board ends in this frame, walking along `axis` (x/y) in direction `sign`.

    The bed is the large silver region touching the frame border on the side being walked
    towards; silver patches inside the board (labels, holes, print) aren't connected to it.
    The edge is measured in `strips` bands across the frame, each needing board before the
    edge, and a robust (Theil-Sen) line through them gives offset and angle.
    Returns (offset_mm from the frame centre along the walk, angle_deg) or None."""
    import numpy as np
    m, s, t, px_per_mm = frame_geometry(im, M, calib_width, axis, sign)
    lab = label_regions(m)
    far = s > s.max() - 2
    keep = [k for k in set(lab[far & (lab > 0)].tolist()) if (lab == k).sum() > 0.01 * m.size]
    bed = np.isin(lab, keep)
    if not bed.any():
        return None
    ev = board_evidence(im)
    pts = []
    cuts = np.linspace(t.min(), t.max(), strips + 1)
    for a, b in zip(cuts[:-1], cuts[1:]):
        sel = (t >= a) & (t < b)
        if (bed & sel).sum() < 10:
            continue
        e = np.percentile(s[bed & sel], 2)                 # where the bright bed starts
        # Where clear board evidence stops, scanning outwards in 1-block bands. Past an
        # edge that hangs over the bed (a PCIe connector, say), the bed is in shadow and
        # far out of focus: a dark smooth band that is neither bright bed nor board.
        ss, es = s[sel], ev[sel]
        bands = np.arange(np.floor(ss.min()), e + 1)
        boardy = [c for c in bands if es[(ss >= c) & (ss < c + 1)].mean() >= 0.3]
        if not boardy:
            continue
        e = min(e, boardy[-1] + 1)
        near = sel & (s < e)
        if near.sum() and (~bed[near]).mean() >= 0.5:      # board before the edge
            pts.append(((a + b) / 2, e))
    if not pts:
        return None
    pts = np.array(pts)
    if len(pts) >= 3:
        slopes = [(pts[j, 1] - pts[i, 1]) / (pts[j, 0] - pts[i, 0])
                  for i in range(len(pts)) for j in range(i + 1, len(pts))]
        k = float(np.median(slopes))
        c = float(np.median(pts[:, 1] - k * pts[:, 0]))
    else:
        k, c = 0.0, float(np.median(pts[:, 1]))
    return c / px_per_mm, math.degrees(math.atan(k))


def cmd_find(args):
    """Walk out from the current position in +X, -X, +Y and -Y until the bed appears,
    measure each edge, then print the outline and the grid that covers it.

    A candidate edge is confirmed before it counts: the camera moves so the candidate sits a
    quarter frame behind the centre, and the frame beyond it must show no board (no
    in-focus detail). A white label or a thick printed logo has board again behind it, so
    it is rejected and the walk goes on."""
    calib = json.load(open(args.calib))
    M, size = calib["px_per_mm"], calib.get("image_size", [6000, 4000])
    fx, fy = fov_mm(M, size)
    g = Grbl(args.port)
    x0, y0, _ = g.ready()
    cam = Camera()
    found = {}
    try:
        cam.live_view(True)
        frame = live_frame(cam)
        for axis, sign in (("x", 1), ("x", -1), ("y", 1), ("y", -1)):
            name = f"{axis}{'+' if sign > 0 else '-'}"
            fov = fx if axis == "x" else fy
            step = args.step * fov / 2                             # stays within half a frame
            x, y, travelled = x0, y0, 0.0

            def advance(d):
                nonlocal x, y, travelled
                travelled += abs(d)
                if axis == "x":
                    x += sign * d
                else:
                    y += sign * d
                g.move_xy(x, y, feed=args.feed)
                time.sleep(args.settle)

            g.move_xy(x, y, feed=args.feed)
            time.sleep(args.settle)
            while travelled < args.max:
                hit = edge_in_frame(live_frame(cam), M, size[0], axis, sign)
                if not hit or abs(hit[1]) > 5:
                    advance(step)
                    continue
                pos = x if axis == "x" else y
                candidate = pos + sign * hit[0]
                back = fov / 4                                     # candidate a quarter frame behind
                advance(hit[0] + back)
                frame = live_frame(cam)
                frac = clear_beyond(frame, M, size[0], axis, sign, -back)
                if frac < args.confirm:
                    print(f"{name}: silver at {axis.upper()}{candidate:.1f} isn't the edge "
                          f"(board continues beyond it, {frac:.0%} clear), walking on", flush=True)
                    advance(step)                                  # always make progress
                    continue
                again = edge_in_frame(frame, M, size[0], axis, sign)
                pos = x if axis == "x" else y
                edge = pos + sign * (again[0] if again and abs(again[1]) <= 5 else -back)
                angle = again[1] if again and abs(again[1]) <= 5 else hit[1]
                found[name] = {"edge": edge, "angle": angle, "at": [x, y], "clear_beyond": frac}
                print(f"{name}: edge at {axis.upper()}{edge:.2f} (angle {angle:+.1f} deg, "
                      f"{frac:.0%} clear beyond it, seen from X{x:.1f} Y{y:.1f})", flush=True)
                break
            else:
                print(f"{name}: no edge within {args.max:.0f} mm", flush=True)
        g.move_xy(x0, y0, feed=args.feed)
    finally:
        cam.close()
    if len(found) < 4:
        sys.exit("Not all four edges found; nothing planned.")
    x_lo, x_hi = found["x-"]["edge"], found["x+"]["edge"]
    y_lo, y_hi = found["y-"]["edge"], found["y+"]["edge"]
    print(f"\nboard: X {x_lo:.2f} .. {x_hi:.2f} ({x_hi - x_lo:.1f} mm), "
          f"Y {y_lo:.2f} .. {y_hi:.2f} ({y_hi - y_lo:.1f} mm)")
    # tile centres sit far enough inside the edges that the photos reach `margin` beyond them
    ix, iy = fx / 2 - args.margin, fy / 2 - args.margin
    sx, sy = x_lo + ix, y_lo + iy
    dx, dy = max(0.0, (x_hi - x_lo) - 2 * ix), max(0.0, (y_hi - y_lo) - 2 * iy)
    json.dump({"edges": found, "start": [sx, sy], "dx": dx, "dy": dy}, open(args.save, "w"), indent=1)
    grid = f"--start {sx:.2f} {sy:.2f} --dx {dx:.2f} --dy {dy:.2f}"
    print(f"grid covering it with {args.margin:g} mm to spare (saved to {args.save}):\n"
          f"  grid_shoot.py plan  {grid}\n  grid_shoot.py trace {grid}\n"
          f"  grid_shoot.py shoot {grid} --out DIR ...")


# ---------------------------------------------------------------- height map
MAP_BLOCKS = (16, 24)      # rows x columns of a live-view frame: blocks of about 1 x 1 mm


def block_sharpness(im, blocks=MAP_BLOCKS):
    """Mean absolute Laplacian of each block of a frame, as a rows x columns array. Only
    compared between heights of the same block, so its scale doesn't matter."""
    import numpy as np
    a = np.asarray(im.convert("L"), dtype=np.float32)
    lap = np.zeros_like(a)
    lap[1:-1, 1:-1] = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1]
                             - a[1:-1, :-2] - a[1:-1, 2:])
    by, bx = blocks
    h, w = a.shape
    return lap[: h // by * by, : w // bx * bx].reshape(by, h // by, bx, w // bx).mean(axis=(1, 3))


def cmd_map(args):
    """At every position of a coarse grid, sweep Z through --top mm in live view and record how
    sharp each ~1 mm block is at each height. stackplan.py turns that into per-photo stacks."""
    import numpy as np
    if args.lens_gap is None:
        print("No --lens-gap: relying on the rig being unable to reach the board (README step 0).")
    elif args.lens_gap < args.top + 2:
        sys.exit(f"--lens-gap {args.lens_gap:g} mm leaves under 2 mm between the lens and a part "
                 f"{args.top:g} mm tall. Lower --top, or check the gap.")
    g = Grbl(args.port)
    x, y, z = g.ready()
    if z < args.z0 - 0.01:
        sys.exit(f"The camera is at Z{z:.2f}, below --z0 {args.z0:.2f}. Raise it first.")
    x0, y0 = args.start if args.start else (x, y)
    M, fov, nx, ny, tiles = load_plan(args, x0, y0)
    offsets = [round(i * args.step, 3) for i in range(int(round(args.top / args.step)) + 1)]
    frames_dir, scores_dir = (os.path.join(args.out, d) for d in ("frames", "scores"))
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(scores_dir, exist_ok=True)
    calib = json.load(open(args.calib))
    manifest_path = os.path.join(args.out, "map.json")
    manifest = {"start": [x0, y0], "dx": args.dx, "dy": args.dy, "overlap": args.overlap,
                "z0": args.z0, "offsets": offsets, "lens_gap": args.lens_gap,
                "px_per_mm": M, "image_size": calib.get("image_size", [6000, 4000]),
                "blocks": list(MAP_BLOCKS), "positions": []}
    per = len(offsets) * 1.05 + 2.5
    print(f"sweep Z{args.z0:.2f} -> Z{args.z0 + args.top:.2f} in {args.step:g} mm steps "
          f"({len(offsets)} live-view frames a position), ~{len(tiles) * per / 60:.0f} min")
    cam = Camera()
    t_start, up = time.time(), True
    try:
        cam.live_view(True)
        for n, (row, col, x, y) in enumerate(tiles, 1):
            name = f"r{row:02d}_c{col:02d}"
            score_path = os.path.join(scores_dir, name + ".npy")
            # XY moves happen at whatever height the last sweep ended on, between z0 and
            # z0 + top. The rig must make that safe (README step 0); --lens-gap double-checks.
            mx, my = g.move_xy(x, y)
            if not (args.resume and os.path.exists(score_path)):
                S = np.zeros((len(offsets), *MAP_BLOCKS), np.float32)
                order = list(range(len(offsets)))
                for i, k in enumerate(order if up else order[::-1]):
                    g.move(z=args.z0 + offsets[k])
                    time.sleep(args.settle if i == 0 else args.zsettle)
                    im = live_frame(cam)
                    S[k] = block_sharpness(im)
                    os.makedirs(os.path.join(frames_dir, name), exist_ok=True)
                    im.save(os.path.join(frames_dir, name, f"dz{offsets[k]:05.2f}.jpg"), quality=85)
                up = not up                       # alternate: no climb back between positions
                np.save(score_path, S)
            manifest["positions"].append({"name": name, "row": row, "col": col, "x": mx, "y": my})
            json.dump(manifest, open(manifest_path, "w"), indent=1)
            left = (time.time() - t_start) / n * (len(tiles) - n)
            print(f"[{n}/{len(tiles)}] {name} X{mx:.2f} Y{my:.2f}  ~{left / 60:.0f} min left",
                  flush=True)
    finally:
        cam.close()
    gap = f" --lens-gap {args.lens_gap:g}" if args.lens_gap is not None else ""
    print(f"done: {len(tiles)} positions in {(time.time() - t_start) / 60:.1f} min -> {args.out}\n"
          f"next: stackplan.py {args.out} --start X Y --dx DX --dy DY --overlap 0.5{gap}")


def cmd_shoot(args):
    g = Grbl(args.port)
    x0, y0, z0 = start_corner(g, args)
    M, fov, nx, ny, tiles = load_plan(args, x0, y0)
    plan = None
    if args.stack_plan:
        if args.stack:
            sys.exit("Use --stack or --stack-plan, not both.")
        plan = json.load(open(args.stack_plan))
        if not plan.get("safe"):
            sys.exit(f"{args.stack_plan} failed stackplan.py's --lens-gap check; it said why.")
        pg = plan["grid"]
        mine = [x0, y0, args.dx, args.dy, args.overlap]
        if any(abs(a - b) > 0.01 for a, b in zip(mine, [*pg["start"], pg["dx"], pg["dy"], pg["overlap"]])):
            sys.exit(f"The plan is for --start {pg['start'][0]} {pg['start'][1]} --dx {pg['dx']} "
                     f"--dy {pg['dy']} --overlap {pg['overlap']}; this grid differs.")
        if z0 < plan["z0"] - 0.01:                      # z0 is still the current Z here
            sys.exit(f"The camera is at Z{z0:.2f}, below the plan's lowest Z{plan['z0']:.2f}. "
                     "Raise it first.")
        z0 = plan["z0"]                                 # stack heights are relative to the map's z0
    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "tiles.json")
    manifest = {"start": [x0, y0, z0], "dx": args.dx, "dy": args.dy, "px_per_mm": M,
                "fov_mm": fov, "nx": nx, "ny": ny, "tiles": []}
    cam = Camera()
    mode = cam.get("autoexposuremode")
    if mode != "Manual" and not args.any_mode:
        cam.close()
        sys.exit(f"Camera mode dial is {mode}; set it to M for even exposure "
                 "(or pass --any-mode).")
    cam.set(iso="100", aperture=args.aperture)
    if mode == "Manual":
        cam.set(shutterspeed=args.shutter)
    if args.only:
        wanted = {n.strip().removesuffix(".jpg") for n in args.only.split(",")}
        tiles = [t for t in tiles if f"r{t[0]:02d}_c{t[1]:02d}" in wanted]
        print(f"only {len(tiles)} of the grid's tiles: {', '.join(sorted(wanted))}")
    stack_dir = os.path.join(args.out, "stack")
    if args.stack:
        os.makedirs(stack_dir, exist_ok=True)
        manifest["stack_dz"] = args.stack
        print(f"focus stack: {len(args.stack)} shots per tile at Z +"
              + ", +".join(f"{d:g}" for d in args.stack) + " mm above the focus height")
    if plan:
        os.makedirs(stack_dir, exist_ok=True)
        manifest["stack_plan"] = os.path.abspath(args.stack_plan)
        counts = [len(plan["tiles"][f"r{t[0]:02d}_c{t[1]:02d}"]) for t in tiles]
        print(f"focus stacks from {args.stack_plan}: {sum(counts)} shots, {min(counts)}-"
              f"{max(counts)} per tile, from Z{z0:.2f} up to Z{z0 + plan['top_dz']:.2f}")
    t_start, up = time.time(), True
    # On an error or Ctrl-C the camera is closed and the machine stays where it is.
    try:
        cam.live_view(True)
        for n, (row, col, x, y) in enumerate(tiles, 1):
            base = f"r{row:02d}_c{col:02d}"
            name = base + ".jpg"
            # Without a plan, XY moves always happen at the focus height z0. With one, they
            # happen at the height the last stack ended on, which the rig must make safe
            # (README step 0).
            mx, my = g.move_xy(x, y)
            entry = {"file": name, "row": row, "col": col, "x": mx, "y": my}
            offsets = plan["tiles"][base] if plan else args.stack
            if offsets:
                shots = {d: os.path.join(stack_dir, f"{base}_z{d:.2f}.jpg") for d in offsets}
                if not (args.resume and all(map(os.path.exists, shots.values()))):
                    # A plan's stacks go up at one tile and down at the next, which saves the
                    # climb back. Without one, Z only ever goes up from z0 and back.
                    order = offsets if (up or not plan) else offsets[::-1]
                    up = not up
                    for i, d in enumerate(order):
                        g.move(z=z0 + d)                  # d >= 0: never below z0
                        time.sleep(args.settle if i == 0 else args.zsettle)
                        cam.capture(shots[d])
                    if not plan:
                        g.move(z=z0)
                entry["stack"] = [{"file": os.path.relpath(shots[d], args.out), "dz": d}
                                  for d in sorted(offsets)]        # lowest Z first
            else:
                dest = os.path.join(args.out, name)
                if not (args.resume and os.path.exists(dest)):
                    time.sleep(args.settle)
                    cam.capture(dest)
            manifest["tiles"].append(entry)
            json.dump(manifest, open(manifest_path, "w"), indent=1)
            left = (time.time() - t_start) / n * (len(tiles) - n)
            print(f"[{n}/{len(tiles)}] {name} X{mx:.2f} Y{my:.2f}  ~{left / 60:.0f} min left",
                  flush=True)
    finally:
        cam.close()
    if args.return_home:
        g.move(z=z0)
        g.move_xy(x0, y0)
    print(f"done: {len(tiles)} photos in {(time.time() - t_start) / 60:.1f} min -> {args.out}")


def stack_offsets(text):
    """'0,0.5,1' -> [0.0, 0.5, 1.0]. Only 0..5 mm: Z never goes below the focus height."""
    ds = sorted(float(v) for v in text.split(","))
    if not ds or ds[0] < 0 or ds[-1] > 5:
        raise argparse.ArgumentTypeError("offsets must be between 0 and 5 mm (Z only moves up)")
    return ds


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=os.environ.get("BOARDSCAN_PORT", "/dev/ttyUSB0"),
                   help="GRBL serial port (env BOARDSCAN_PORT, default /dev/ttyUSB0)")
    p.add_argument("--calib", default=os.environ.get("BOARDSCAN_CALIB", "calib.json"),
                   help="calibration file (env BOARDSCAN_CALIB, default ./calib.json)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    c = sub.add_parser("calibrate")
    c.add_argument("--dist", type=float, default=3.0, help="test move, mm (default 3)")
    c.add_argument("--settle", type=float, default=1.5)
    e = sub.add_parser("edge")
    e.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"), required=True,
                   help="start point on the bed, outside the board (machine coordinates)")
    e.add_argument("--dir", choices=["x+", "x-", "y+", "y-"], required=True,
                   help="direction to step, toward the board")
    e.add_argument("--step", type=float, default=2.0)
    e.add_argument("--max", type=float, default=150.0, help="give up after this many mm")
    e.add_argument("--threshold", type=float, default=25.0)
    e.add_argument("--feed", type=float, default=600)
    f = sub.add_parser("find")
    f.add_argument("--step", type=float, default=0.85,
                   help="step as a fraction of half the field of view (default 0.85)")
    f.add_argument("--max", type=float, default=200.0, help="give up after this many mm per direction")
    f.add_argument("--margin", type=float, default=2.0, help="mm the photos reach beyond the board")
    f.add_argument("--settle", type=float, default=0.5, help="s to wait after a move")
    f.add_argument("--confirm", type=float, default=0.8,
                   help="fraction of the frame beyond an edge that must be clear of board (default 0.8)")
    f.add_argument("--feed", type=float, default=1500)
    f.add_argument("--save", default="find.json")
    for name in ("plan", "trace", "shoot", "map"):
        q = sub.add_parser(name)
        q.add_argument("--dx", type=float, required=True, help="mm to the opposite corner, signed")
        q.add_argument("--dy", type=float, required=True, help="mm to the opposite corner, signed")
        q.add_argument("--start", type=float, nargs=2, metavar=("X", "Y"),
                       help="grid corner, machine coordinates (default: current position)")
        q.add_argument("--overlap", type=float, default=0.3)
        q.add_argument("--settle", type=float, default=0.5 if name == "map" else 1.5,
                       help="s to wait after a move")
        q.add_argument("--est-exposure", type=float, default=1.6, help="for the time estimate")
        if name == "map":
            q.add_argument("--out", required=True)
            q.add_argument("--z0", type=float, required=True,
                           help="lowest Z of the sweep, about 1.5 mm below where the board is sharp")
            q.add_argument("--top", type=float, default=16.0,
                           help="mm the sweep climbs above --z0 (default 16)")
            q.add_argument("--step", type=float, default=1.0, help="mm between frames (default 1)")
            q.add_argument("--lens-gap", type=float,
                           help="optional check: mm from the front of the lens to the plane in "
                                "focus (measured). Without it, the rig must make reaching the "
                                "board impossible (README step 0)")
            q.add_argument("--zsettle", type=float, default=0.3, help="s to wait after a Z step")
            q.add_argument("--resume", action="store_true", help="skip positions already swept")
        if name == "trace":
            q.add_argument("--feed", type=float, default=600, help="mm/min (default 600 = 10 mm/s)")
        if name == "shoot":
            q.add_argument("--out", required=True)
            q.add_argument("--shutter", default="1.6", help="gphoto2 shutterspeed value")
            q.add_argument("--aperture", default="16")
            q.add_argument("--resume", action="store_true", help="skip tiles already on disk")
            q.add_argument("--any-mode", action="store_true")
            q.add_argument("--no-return", dest="return_home", action="store_false")
            q.add_argument("--only", help="comma-separated tiles to shoot, e.g. r07_c05,r05_c07")
            q.add_argument("--stack", type=stack_offsets,
                           help="focus stack: Z offsets in mm above the focus height, e.g. 0,0.5,1,1.5,2")
            q.add_argument("--stack-plan",
                           help="per-tile stacks from stackplan.py (plan.json), instead of --stack")
            q.add_argument("--zsettle", type=float, default=0.6, help="s to wait after a Z step")
    args = p.parse_args()
    {"status": cmd_status, "calibrate": cmd_calibrate, "plan": cmd_plan, "trace": cmd_trace,
     "shoot": cmd_shoot, "edge": cmd_edge, "find": cmd_find, "map": cmd_map}[args.cmd](args)


if __name__ == "__main__":
    main()
