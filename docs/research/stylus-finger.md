# Stylus as a finger — notes for the touch rig

Turning the CNC into a tapper and scroller for a touchscreen, with a webcam and a local vision
model deciding what to do. These are working notes. Points marked **(test)** are reasoning
that hasn't been checked on the real rig yet.

## Safety first: the Z axis can crush a screen

A 0.45 Nm stepper driving a 1204 ball screw (4 mm lead, ~90 % efficient) can push roughly
`2π · 0.45 · 0.9 / 0.004 ≈ 640 N`, about **65 kg-force**. A rigidly mounted pen that overshoots
Z zero by a millimetre will crack glass without the motor even noticing.

- **Mount the stylus with spring compliance.** It should slide in its holder against a light
  spring, with a few mm of travel, so the screen only ever sees the spring force. Plan taps to
  press inside that travel (e.g. 1–2 mm past first contact).
- **Set Z zero at "just touching", carefully,** in small jog steps (0.1 mm) when finding it.
- **If the pen sits in the spindle collet, unplug the spindle's power connector** (the red/black
  connector), so an accidental `M3` can't spin it. Easier still: take the spindle out and
  put a printed holder in the 52 mm mount.
- Keep soft limits in mind: they're off (`$20=0`). Once homing is verified, enable them so a
  bad coordinate from the AI can't drive the gantry into the frame.

## Making a capacitive touch register **(test)**

A passive capacitive stylus works because the hand holding it couples it to a large conductive
body. Clamped in a plastic holder on a machine, it will most likely **not register** at all.
Things to try, in order:

1. Run a wire from the stylus's metal barrel to the CNC's aluminium frame.
2. If that's not enough, wire it to mains earth or to a large metal plate.
3. Use a stylus with a conductive tip of reasonable size (~6 mm+). Tiny fine-tip passive
   styluses are fussier.

An *active* stylus (e.g. one that pairs with a specific tablet) doesn't need this, but only
works on its own device. Which stylus and which screen still has to be written down here.

## Speed with factory settings

With the current settings (max 2000 mm/min = 33 mm/s, accel 20 mm/s²):

| Action | Time (approx.) |
|---|---|
| 3 mm Z press + 3 mm lift | ~1.5 s |
| 100 mm XY move | ~4.7 s |

Acceleration is the bottleneck: at 20 mm/s² it takes 28 mm just to reach top speed. The pen
is far lighter than a cutting load, so acceleration can probably be raised a lot
**(test)**, e.g. step `$120–$122` up through 50 → 100 → 200 mm/s² and watch for lost steps.
At 200 mm/s² the same tap drops to ~0.5 s and the 100 mm move to ~3.2 s (by then the
max rate is the limit). The factory values are recorded in [machine.md](../machine.md) for restoring.

Scrolling is "press, drag, lift". A fast flick may not register as a fling at these
accelerations, so slow, deliberate drags plus a pause before lifting are the safer bet.

## Geometry and calibration

- The screen lies flat on the bed, clamped, inside the 300 × 300 mm area. Pen length plus
  device thickness must fit inside the 78 mm of Z travel.
- **Camera:** fixed above the bed, off to one side so the gantry doesn't block it. The gantry and
  pen will still hide part of the screen, so **park the pen out of view before grabbing a frame**.
- **Pixel → machine mapping:** the screen is a plane and a fixed camera sees it through a
  homography. Calibrate by jogging the pen tip to the 4 screen corners (or tapping known
  targets) and recording machine X/Y for each, matched with their pixel positions in the camera image.
  Re-calibrate whenever the device or camera moves.
- Homing gives a repeatable machine origin, so calibration survives a power cycle. Without
  homing, position after power-on is whatever it was when the machine was switched off.

## How software will drive it

Only one process can own `/dev/ttyUSB0`. Two options for the AI loop:

1. **A small "finger" service on the computer the CNC is plugged into, owning the serial
   port** (pyserial). It exposes `tap(x, y)`, `swipe(x1, y1, x2, y2)`, `park()` and `status()`
   in screen coordinates. Fewest moving parts and lowest latency. CNCjs has to be stopped
   while it runs.
2. **Drive CNCjs over its socket.io API.** CNCjs keeps the port, so the web UI stays usable for
   watching and stepping in by hand. It needs a JWT signed with the `secret` from
   CNCjs's configuration file. The API shape (`open`, `write`, `command … gcode`) is from the
   CNCjs pendant examples **(check when building)**.

Option 1 is probably right for the AI loop; keep CNCjs for manual setup and calibration.

A tap in G-code terms (absolute work coordinates, Z0 = just touching):

```
G90 G21
G0 Z5            ; lift
G0 X120 Y80      ; move over target
G1 Z-1.5 F1500   ; press into the spring
G4 P0.08         ; hold briefly
G0 Z5            ; lift
```

Wait for `Idle` in the `?` status report before grabbing the next camera frame. `ok` only
means the line was queued, not that the move finished.

## Not yet in place

- No webcam on the computer the CNC is plugged into yet (`/dev/video*` absent). Once one is
  attached, CNCjs's Webcam widget can show it, either straight from the browser's camera or
  via an MJPEG stream (e.g. ustreamer) for remote viewing.
- Open questions: which stylus, which touchscreen device, which limit switches are fitted and
  where home is, camera model and placement.
