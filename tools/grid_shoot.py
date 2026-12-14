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
  grid_shoot.py shoot --dx 250 --dy -95 --out DIR [--stack 0,0.75,1.5] [--only r07_c05,...]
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


def frame_contrast(cam):
    """Std-dev and mean of the centre of a live-view frame (~1.5 mm square).
    Board (black mask, white print, parts) scores ~60, the plain bed ~8."""
    import io
    from PIL import Image, ImageStat
    im, good = None, 0
    for _ in range(8):                      # first frames can be stale or empty
        try:
            cf = cam.cam.capture_preview()   # keep cf alive: the data points into it
            data = bytes(cf.get_data_and_size())
            im = Image.open(io.BytesIO(data)).convert("L")
            good += 1
            if good == 2:
                break
        except Exception:
            time.sleep(0.2)
    if im is None:
        raise RuntimeError("no usable live-view frame from the camera")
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


def cmd_shoot(args):
    g = Grbl(args.port)
    x0, y0, z0 = start_corner(g, args)
    M, fov, nx, ny, tiles = load_plan(args, x0, y0)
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
    t_start = time.time()
    # On an error or Ctrl-C the camera is closed and the machine stays where it is.
    try:
        cam.live_view(True)
        for n, (row, col, x, y) in enumerate(tiles, 1):
            base = f"r{row:02d}_c{col:02d}"
            name = base + ".jpg"
            mx, my = g.move_xy(x, y)                      # always at the focus height z0
            entry = {"file": name, "row": row, "col": col, "x": mx, "y": my}
            if args.stack:
                shots = [os.path.join(stack_dir, f"{base}_z{d:.2f}.jpg") for d in args.stack]
                if not (args.resume and all(map(os.path.exists, shots))):
                    for i, (d, shot) in enumerate(zip(args.stack, shots)):
                        g.move(z=z0 + d)                  # d >= 0: only ever up, away from the board
                        time.sleep(args.settle if i == 0 else args.zsettle)
                        cam.capture(shot)
                    g.move(z=z0)
                entry["stack"] = [{"file": os.path.relpath(s, args.out), "dz": d}
                                  for s, d in zip(shots, args.stack)]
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
    for name in ("plan", "trace", "shoot"):
        q = sub.add_parser(name)
        q.add_argument("--dx", type=float, required=True, help="mm to the opposite corner, signed")
        q.add_argument("--dy", type=float, required=True, help="mm to the opposite corner, signed")
        q.add_argument("--start", type=float, nargs=2, metavar=("X", "Y"),
                       help="grid corner, machine coordinates (default: current position)")
        q.add_argument("--overlap", type=float, default=0.3)
        q.add_argument("--settle", type=float, default=1.5, help="s to wait after a move")
        q.add_argument("--est-exposure", type=float, default=1.6, help="for the time estimate")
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
            q.add_argument("--zsettle", type=float, default=0.6, help="s to wait after a Z step")
    args = p.parse_args()
    {"status": cmd_status, "calibrate": cmd_calibrate, "plan": cmd_plan,
     "trace": cmd_trace, "shoot": cmd_shoot, "edge": cmd_edge}[args.cmd](args)


if __name__ == "__main__":
    main()
