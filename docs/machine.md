# Genmitsu 3030-PROVer MAX — the machine

What the CNC actually is, what its controller reports, and the quirks found so far.
Model confirmed from the firmware (`3030_PROVerMAX_Firmware_V3.0`) and the manufacturer's
manual (`101-60-3030PVM`, V1.0, June 2023). Not to be confused with the newer
**3030-PROVer Ultra** (710 W spindle, ~313 × 307 × 78.5 mm).

## Spec sheet (from the manual)

| | |
|---|---|
| Work area | 300 × 300 × 78 mm (firmware max travel: 300 / 300 / 80 mm) |
| Overall size | 544 × 523 × 412 mm |
| Frame | all aluminium |
| Motion | HG15 linear guides + 1204 ball screws on X, Y, Z |
| Steppers | 1.68 A, 0.45 Nm |
| Spindle | 48 V DC, 300 W, ER11 (1/8" collet supplied); spindle mount takes 52 mm and 65 mm bodies |
| Controller | 32-bit MCU, "GRBL 1.1h compatible", USB via CH340 serial chip, **115200 baud** |
| Max speed | 2000 mm/min |
| Power | AC 110/230 V switching supply in a separate box; manual says no extension cords / power strips |
| In the box | offline controller (handheld, with SD card), (2) limit switches, Z-probe kit, clamps, air-cooling hose, E-stop |
| Options | 4th-axis rotary, 10 W laser module, dust shoe |

## Control board ports

From the manual's wiring section: power, **A axis**, air pump, handwheel, laser module, USB,
offline-controller cable (3-, 14- and 6-pin), Y-axis motor, and a combined **Y/E/P** port
(Y limit switch, emergency stop, probe).

## How it shows up on the computer it is plugged into

```
Bus 001 Device 008: ID 1a86:7523 QinHeng Electronics CH340 serial converter
/dev/ttyUSB0  ->  /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0   (root:dialout 660)
```

The `ch341` kernel driver binds it out of the box; no driver install needed on Linux.

## What the firmware reports (read 2026-11-19, nothing changed)

```
$I   [VER:ARM32 V3.0.20230816:]
     [OPT:VZL,35,254]
?    <Idle|MPos:0.000,-8.300,0.000,0.000|Bf:35,254|FS:0,0|Pn:RHS|WCO:0.000,0.000,0.000,0.000>
$G   [GC:G0 G54 G17 G21 G90 G94 M5 M9 T0 F0 S0]
$#   all work offsets (G54–G59, G28, G30, G92) at 0
```

Note the status report has **four axes** (X, Y, Z, A): this is Genmitsu's own 32-bit firmware
that speaks the GRBL protocol, not stock AVR grbl.

### `$$` — full settings dump (factory values, keep as the restore point)

```
$0=10        step pulse, µs
$1=255       step idle delay, ms (255 = motors stay energised)
$2=0         step port invert mask
$3=3         dir port invert mask
$4=0         step enable invert
$5=1         limit pins invert
$6=1         probe pin invert
$10=3        status report mask
$11=0.010    junction deviation
$12=0.002    arc tolerance, mm
$13=0        report inches
$20=0        soft limits      OFF
$21=1        hard limits      ON
$22=1        homing cycle     ON
$23=3        homing dir invert mask (X and Y bits set)
$24=100      homing feed, mm/min
$25=500      homing seek, mm/min
$26=250      homing debounce, ms
$27=1.000    homing pull-off, mm
$30=12000    max spindle rpm
$31=0        min spindle rpm
$32=0        laser mode
$100=800     X steps/mm
$101=800     Y steps/mm
$102=800     Z steps/mm
$103=177.777 A steps/deg
$110=2000    X max rate, mm/min
$111=2000    Y max rate, mm/min
$112=2000    Z max rate, mm/min
$113=1000    A max rate
$120=20      X accel, mm/s²
$121=20      Y accel, mm/s²
$122=20      Z accel, mm/s²
$123=20      A accel
$130=300     X max travel, mm
$131=300     Y max travel, mm
$132=80      Z max travel, mm
$133=9999    A max travel
```

## Quirks found so far

- **No welcome banner on connect.** Opening the port does not reset this board (unlike AVR
  Arduino-based grbl boards), so senders that wait for `Grbl 1.1h ['$' for help]` sit there
  looking disconnected. Fix: send a soft reset (`Ctrl-X`, byte `0x18`) once after opening.
  In CNCjs that is the red **Reset** button.
- **Boots to Idle even though homing is enabled.** Stock grbl with `$22=1` boots into Alarm
  until you home. This firmware doesn't, so position is **not** trustworthy after power-on until
  you home. At the time of reading, MPos already showed Y = −8.3: it had moved since power-on.
- **`Pn:RHS` in every status report.** The reset, feed-hold and cycle-start input pins read as
  active, yet the machine sits in Idle and accepts commands, so the firmware seems to ignore
  them. This is probably wiring or pin inversion on the board. It looks harmless, but don't rely
  on those pins.
- **Soft limits are off.** A jog past the end of travel will drive into the frame, or trip a
  limit switch if one is fitted on that axis. Turn on `$20=1` only after homing is known to work.
- **Slow acceleration.** At 20 mm/s², getting to the 2000 mm/min (33 mm/s) top speed takes
  1.7 s and 28 mm. That's fine for cutting but sluggish for tapping; see [stylus-finger.md](research/stylus-finger.md).
- **Unknown: which limit switches are physically fitted.** The kit ships *(2)* limit switches,
  and the Y/E/P port carries the Y one. Check visually that X, Y and Z each have a switch
  before pressing **Homing** for the first time.
- `$23=3` means X and Y home in the opposite direction to Z. Which physical corner that is
  still needs checking on the machine.

Found on 2026-12-14, while driving the machine from a script (see the [boardscan README](../README.md)):

- **Firmware is "Grbl 1.1f / Grbl for ARM32 V3.0"**, a vendor port, not stock grbl. It printed
  this banner after a limit trip.
- **Limit switches exist at the X− and Y+ ends of travel, and they work.** A trip prints
  `[MSG:Check Limits]`, raises `ALARM:3` and resets the controller. Machine position is kept,
  but treat it as approximate afterwards. `$X` unlocks it, and then you can move away. Without
  homing, the coordinates are relative to wherever the machine was at power-on. In that session
  the X− end was at about MPos X−87.7 and the Y+ end at about Y113.4. Those numbers are only
  valid until the next power cycle.
- **`ok` doesn't mean "done", not even for `G4`.** Stock grbl holds back the `ok` of a `G4` dwell
  until all motion has finished. This firmware sometimes sent it while still in `Run`. To know a
  move has finished, poll `?` until it reports `Idle` *at the target position*.
- **CNCjs doesn't lock the serial port.** Another program can open `/dev/ttyUSB0` while CNCjs
  has it open, and the two then steal each other's replies. Check `/proc/*/fd`, not just `fuser`.
- **CH340 "empty reads":** pyserial sometimes raises *"device reports readiness to read but
  returned no data"*. Catch it and retry the read; nothing is wrong.

## Manufacturer resources

- Resource page: <https://docs.sainsmart.com/article/fov840u38d-3030-prover-max>
- User manual (PDF, 5 MB, EN/DE/JP): <https://genmitsu.s3.us-east-1.amazonaws.com/101-60-3030PVM/Genmitsu_3030_PROVer_MAX_Manual_V1.0_202307.pdf>
- Firmware V3.0 (zip): <https://genmitsu.s3.us-east-1.amazonaws.com/101-60-3030PVM/3030_PROVerMAX_Firmware_V3.0.zip>
- SD card contents (Candle, samples): <https://genmitsu.s3.us-east-1.amazonaws.com/101-60-3030PVM/Genmitsu_3030PRO_MAX_SD_Files.zip>
- Offline controller guide: <https://genmitsu.s3.us-east-1.amazonaws.com/101-63-CTL4040/Genmitsu_4040_PRO_Offline_Controller_User_Guide.pdf>
- GRBL error codes: <https://docs.sainsmart.com/article/dm4jbd5jce-grbl-error-codes>
- Limit switch / homing guide: <https://docs.sainsmart.com/article/bi9jhbfgjf-how-to-use-limit-switches-to-maintain-positional-accuracy-between-cnc-operations>
- Officially suggested senders: Candle (GrblControl, Windows), UGS. gSender and CNCjs also work
  because the board speaks the GRBL protocol.
