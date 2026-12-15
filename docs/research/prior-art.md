# CNC + camera scanning: prior art for tiled, focus-stacked, stitched imaging

Date researched: 2026-12-14

Source labels: **[primary]** = the project's own repo (README, docs, source), official vendor docs, papers or blog posts by the project's authors. **[secondary]** = press and third-party write-ups. **[community]** = forums, Hackaday.io project pages, Reddit-style threads. Repo dates were read from the GitHub and GitLab APIs on 2026-12-14. "Last commit" means the last commit on the default branch. *Inference* marks my own reasoning, not something a source states.

## Short answer

- **We are partly reinventing the wheel, but no single project replaces our pipeline.** Every piece exists. However, no open-source project found drives a **GRBL machine and a gphoto2 DSLR together**. The closest is **pyuscope (Labsmore, John McMaster)**: it drives GRBL over serial, and it even ships a stage config for a Genmitsu PROVer v2. It focus-stacks with the same `align_image_stack` + `enfuse --hard-mask` recipe as our `stack.py`, and it stitches with Fiji, seeded from stage positions. But its cameras are GStreamer-only (Touptek, V4L2, libcamera, Pi camera), with no gphoto2.
- **Biggest win: replace the stitching in `mosaic.py` with `openflexure-stitching`** (LGPL-3.0+, v0.3.1 in Aug 2026, commits in Dec 2026). It uses our algorithm: start from stage positions, cross-correlate the overlaps, solve a thresholded least squares, then take each pixel from the nearest tile centre with no averaging. On top of that it adds caching, automatic outlier thresholds, diagnostic plots, and pyvips output (DZI or pyramidal TIFF) for a gigapixel result. The alternative is **Fiji Grid/Collection stitching**, using pyuscope's ready-made headless macro.
- **Focus stacking: keep enfuse as the baseline and A/B test `focus-stack`.** `focus-stack` (MIT, v1.5 in Jan 2026) is the one free alternative with a Linux CLI. pyuscope and scAnt both use exactly our enfuse settings. **Zerene Stacker** ($39-$289, has a Linux build) is the paid quality reference. **Helicon Focus has no Linux build.**
- **Keep `grid_shoot.py`.** No end-to-end project handles both our camera and our firmware quirk. OpenPnP waits for GRBL moves to finish with `G4 P0`, which is exactly what our ARM32 vendor firmware gets wrong. pyuscope waits by polling for `Idle`, but doesn't check that the machine is at the target.
- **Ideas worth taking from these projects, not code:**
  - backlash-compensated moves (approach every tile from the same direction), and calibrating scale and backlash on a fiducial (pyuscope);
  - a 3-point focus plane, for boards that are tilted or warped (pyuscope XY3P, bunnie's IRIS);
  - JPEG frame size as a cheap sharpness metric for autofocus (OpenFlexure).
- **Optics, outside the original question:** at 1:1, f/16 behaves like f/32. Zerene's 1:1 table puts f/11 and f/16 in its "avoid if possible" (diffraction) group and recommends roughly f/4-f/8 ([primary, Zerene DOF table](https://zerenesystems.com/cms/stacker/docs/tables/macromicrodof)). Since we focus-stack anyway, a wider aperture with more Z slices should give a sharper result *(inference; not tested)*.

## 1. End-to-end projects (stage + camera + stitching)

### 1.1 pyuscope (Labsmore / John McMaster, siliconpr0n die imaging)

- **What it is:** "pyuscope controls digital microscopes using Python", focused on "high resolution panoramas". It has a GUI (Argus), panoramas with 2D and 3D tracking, focus stacking, HDR, batch jobs and "CloudStitch" [primary, [README](https://github.com/Labsmore/pyuscope/blob/main/README.md)]. It also has a headless script runner (`app/headless.py`) and a web/JSON API server [primary, [headless main.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/app/headless/main.py), README].
- **Repo, licence, maintenance:** [github.com/Labsmore/pyuscope](https://github.com/Labsmore/pyuscope), **BSD-2-Clause**. It is very active: the last commit on `main` was 2026-11-28, and there were about 100 commits in Oct-Nov 2026. `pyproject.toml` says version 4.7.0. The newest git tag, however, is v4.5.0 (2024-01-23). The README tells users to clone `--branch stable-latest`, and that branch's last commit is also 2024-01-23. **Gotcha:** the recommended branch is almost three years behind `main`.
- **GRBL over serial: yes.** "Microscopes tend to be based on a GRBL motion controller + a Touptek USB camera"; LinuxCNC and V4L flows "aren't currently actively developed" [primary, README]. GRBL support arrived in v3.0.0 [primary, [VERSION.md](https://github.com/Labsmore/pyuscope/blob/main/VERSION.md)]. The driver is [`uscope/motion/grbl.py`](https://github.com/Labsmore/pyuscope/blob/main/uscope/motion/grbl.py):
  - It auto-detects CH340 ports (`/dev/serial/by-id/usb-1a86_USB_Serial-*`), or takes the port from `GRBL_PORT`.
  - It moves with `$J=G90 ...` jog commands, and `wait_idle()` polls `?` until the status is `Idle`, with a stall timeout.
  - It reads `MPos` by zipping the values with `"xyz"`, so our 4-axis status line (X, Y, Z, A) should parse; the extra A value is simply dropped *(inference from the code)*.
- **A Genmitsu stage config already exists:** [`configs/motion/prover-v2/stage.j5`](https://github.com/Labsmore/pyuscope/blob/main/configs/motion/prover-v2/stage.j5), labelled "Genmitsu PROVer v2 CNC chassis", uses `"hal": "grbl-ser"`. **Gotchas if we reused it:**
  - It pushes its own `$100-$132` values to the controller (for example steps/mm 800 -> 500, combined with a 1.6 axis scalar). `GRBL.configure()` sends `grbl_settings` as commands at startup [primary, grbl.py `configure()`]. That would overwrite our factory `$$` values, which [machine.md](../machine.md) keeps as the restore point.
  - It runs a homing cycle during configure unless the config says `limit_switches` is false (grbl.py `home()`). Our machine only has limit switches at X- and Y+.
  - `wait_idle()` doesn't check that `MPos` equals the target. With our "early `ok`" firmware we would want to confirm that a move has actually started and ended at the target *(inference)*.
- **DSLR via gphoto2: no.** The imager plugins are `gst-videotestsrc`, `gst-toupcamsrc`, `gst-libcamerasrc`, `gst-v4l2src` (plus camera-specific variants) and `picam2src` [primary, [aplugins.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/imager/plugins/aplugins.py)]. Neither the repo nor its issues mention gphoto2 or DSLRs; a search for "gphoto", "DSLR" and "canon" returned nothing. Adding one would mean writing a new imager plugin against the `Imager` base class (`get()`, `take()`, properties) [primary, [imager.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/imager/imager.py)]. The design assumes a live video stream, and a 1.3 s DSLR capture doesn't fit that model well *(inference)*.
- **Focus stacking:** `StackEnfusePlugin` runs `align_image_stack -l [-x -y] [-m] --use-given-order -a ...`, then `enfuse --exposure-weight=0 --saturation-weight=0 --contrast-weight=1 --hard-mask` [primary, [imagep/plugins.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/imagep/plugins.py)]. That is essentially our `stack.py`.
- **Stitching:**
  - [`uscope/fiji_stitch.py`](https://github.com/Labsmore/pyuscope/blob/main/uscope/fiji_stitch.py) writes `TileConfiguration.txt` from the scan's stage coordinates. It then runs Fiji `--headless` with a macro: Grid/Collection, "Positions from file", `compute_overlap subpixel_accuracy`, regression threshold 0.30, Linear Blending, and "Stack to RGB" for colour tiles.
  - [`cloud_stitch.py`](https://github.com/Labsmore/pyuscope/blob/main/uscope/cloud_stitch.py) uploads to Labsmore's CloudStitch service through AWS (boto3), which needs credentials from Labsmore.
  - John McMaster's older Hugin-based [xystitch](https://github.com/JohnDMcMaster/xystitch) calls itself "old and crusty". Its last commit was 2024-04-18, and it has **no licence file**. Its `xy-stack` uses Zerene Stacker [primary, xystitch README].
- **Autofocus, board finding, planning:**
  - Autofocus scores the centre third of the image with a median blur and the variance of the Laplacian, then does a coarse and a fine Z sweep (±3 steps). The step size comes from the objective's NA [primary, [autofocus.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/imager/autofocus.py)].
  - `die_finder.py` classifies blocks as substrate or not, walks the die edges, and finds and checks the corners. `die_setup.py` then autofocuses three corners for the XY3P planner, which "scans a parallelogram" [primary, [die_finder.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/imagep/die_finder.py), [die_setup.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/script/die_setup.py)]. This is the counterpart of our live-view edge finder.
  - The planner overlaps tiles by 30% by default (`step` 0.7), has a settle time (`tsettle`) and optional backlash compensation. It notes that "By default a serpintine is done but will have backlash" [primary, [PLANNER.md](https://github.com/Labsmore/pyuscope/blob/main/PLANNER.md)].
  - Calibrations measure µm/pixel and XY backlash from a fiducial by phase correlation [primary, [cal/calibrations/scale.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/cal/calibrations/scale.py), [backlash_xy.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/cal/calibrations/backlash_xy.py)].
- **What it would replace:** all three of our scripts, in principle. In practice the missing gphoto2 support and the GRBL-settings and homing assumptions make adopting it a multi-day porting job (see section 6).

### 1.2 OpenFlexure Microscope server, and openflexure-stitching

- **Server:** [gitlab.com/openflexure/openflexure-microscope-server](https://gitlab.com/openflexure/openflexure-microscope-server), **GPL-3.0**. The default branch is `v3`; its last commit was 2026-12-11, and the latest release is v3.0.0-beta1 (2026-09-01).
  - **Hardware:** stage classes exist only for `sangaboard` and `dummy`, and camera classes only for `picamera`, `opencv` and `simulation` [primary, [things/stage/](https://gitlab.com/openflexure/openflexure-microscope-server/-/tree/v3/src/openflexure_microscope_server/things/stage), [things/camera/](https://gitlab.com/openflexure/openflexure-microscope-server/-/tree/v3/src/openflexure_microscope_server/things/camera)]. **No GRBL and no gphoto2.**
  - **Autofocus:** "uses sharpness calculated from the file size of the images in the MJPEG stream" while monitoring the stage position. It also has a "smart stack" that centres the Z-stack on the sharpest image [primary, [things/autofocus.py](https://gitlab.com/openflexure/openflexure-microscope-server/-/blob/v3/src/openflexure_microscope_server/things/autofocus.py)].
  - **Finding the sample:** `background_detect.py` decides "if the camera is imaging sample or background", based on a stored background image. The `SmartSpiral` planner spirals out from the sample and adjusts "when background is detected" [primary, [background_detect.py](https://gitlab.com/openflexure/openflexure-microscope-server/-/blob/v3/src/openflexure_microscope_server/things/background_detect.py), [scan_planners.py](https://gitlab.com/openflexure/openflexure-microscope-server/-/blob/v3/src/openflexure_microscope_server/scan_planners.py)].
  - **Calibration:** camera-to-stage calibration from moves plus `displacement_between_images` from openflexure-stitching [primary, [camera_stage_mapping.py](https://gitlab.com/openflexure/openflexure-microscope-server/-/blob/v3/src/openflexure_microscope_server/things/camera_stage_mapping.py)]. This is the same idea as our two-move phase-correlation calibration.
- **Stitcher:** [gitlab.com/openflexure/openflexure-stitching](https://gitlab.com/openflexure/openflexure-stitching), **LGPL-3.0+**. The last commit was 2026-12-07 ("auto-overlap"); v0.3.1 came out 2026-08-24 on GitLab and PyPI. Install with `pip install openflexure-stitching` (Python >= 3.10, pyvips bundled) [primary, [README](https://gitlab.com/openflexure/openflexure-stitching/-/blob/main/README.md)]. How it works, per the README:
  - It loads stage positions from EXIF, or "infer[s] the stage positions from the file name".
  - It cross-correlates overlapping pairs with FFTs, padding the images to resolve the circular ambiguity.
  - It runs a least squares fit with thresholds on "stage discrepancy" and "peak quality". The thresholds are tuned automatically, using RMS error as the quality metric. The correlations are cached, so a re-run, or a scan that grows, only computes new pairs.
  - It writes JPEG, DZI or pyramidal TIFF, plus an `OFMTileConfig.txt` that Fiji can read.
  - It does "no averaging between images".
- **Input format for non-OpenFlexure images:**
  - The CLI option `--csm-matrix [[a,b],[c,d]]` "converts any input coordinates into pixels"; without it, the coordinates are treated as pixels [primary, [`__main__.py`](https://gitlab.com/openflexure/openflexure-stitching/-/blob/main/src/openflexure_stitching/__main__.py)].
  - Positions are read from file names such as `image_-6393_-26665.jpg`. **Gotcha:** "Float positions in the filename are ignored", so name our tiles in integer µm [primary, [openflexure_metadata `get_stage_position`](https://gitlab.com/openflexure/openflexure-metadata/-/blob/main/src/openflexure_metadata/metadata.py)].
  - The default compositing is `"nearest"`: "each pixel in the final image comes from the tile with the centre closest to that pixel". That is a hard Voronoi seam, close to our "seam" blend but without our ~6 px soft edge [primary, [stitching/stitch.py](https://gitlab.com/openflexure/openflexure-stitching/-/blob/main/src/openflexure_stitching/stitching/stitch.py)].
  - Tuning options are `--high-pass-sigma`, `--minimum-overlap` (or `auto`), `resize` (shrink before the FFT) and `priority=memory` [primary, [settings.py](https://gitlab.com/openflexure/openflexure-stitching/-/blob/main/src/openflexure_stitching/settings.py)].
- **What it would replace:** the refinement and blending core of `mosaic.py`. Our `px_per_mm` matrix from `tiles.json` becomes the `--csm-matrix`, after converting units to µm and checking the sign and axis order *(inference)*.

### 1.3 scAnt (open-source insect scanner)

- [github.com/evo-biomech/scAnt](https://github.com/evo-biomech/scAnt), **MIT**. Last commit 2026-03-09; latest release V_1.3.0 (2024-04-16). Paper: Plum & Labonte, PeerJ 2021 [primary, [peerj.com/articles/11155](https://peerj.com/articles/11155/)].
- **Hardware:** designed "for use with FLIR Blackfly cameras, and Pololu USB Stepper drivers". It is tested on Windows 10 and Ubuntu 18.04 [primary, [README](https://github.com/evo-biomech/scAnt/blob/master/README.md)]. Motion goes through Pololu Tic (`ticcmd`), not G-code [primary, [scripts/Scanner_Controller.py](https://github.com/evo-biomech/scAnt/blob/master/scripts/Scanner_Controller.py)].
  - **DSLR on Windows only, via digiCamControl** (`CameraControlCmd.exe`). The README still says "Ubuntu support will be added soon" [primary, README; [GUI/Live_view_DSLR.py](https://github.com/evo-biomech/scAnt/blob/master/GUI/Live_view_DSLR.py)]. No gphoto2 code or issue was found.
  - FLIR users must stay on legacy Spinnaker 1.29-2.7, because 3.0 "causes the scAnt application to freeze" (README).
- **Stacking:** [`processStack.py`](https://github.com/evo-biomech/scAnt/blob/master/processStack.py) first rejects blurred frames by variance of the Laplacian. On Linux it then runs `align_image_stack -m -x -c 200` and `enfuse --exposure-weight=0 --saturation-weight=0 --contrast-weight=1 --hard-mask --contrast-edge-scale=1`. It uses PetteriAimonen's `focus-stack` only on non-Linux platforms, as an "experimental" option. v1.3 advertises focus-stack as its "New faster stacking method" (README).
- **Fit:** low. It is a turntable photogrammetry rig, not an XY tiler. Its stacking recipe confirms ours, and `--contrast-edge-scale=1` and `-c 200` are worth trying.

### 1.4 OpenPnP: vision for finding the board

- [github.com/openpnp/openpnp](https://github.com/openpnp/openpnp), **GPL-3.0**. Release 2.6 came out 2026-03-01; the last commit on `main` was 2026-02-27, and the repo had pushes up to 2026-11-30.
- **GRBL: yes, through `GcodeDriver`.** The setup assistant detects `FIRMWARE_NAME` containing "Grbl". For GRBL, it sets the "wait for moves to complete" command to **`G4 P0`** instead of `M400` [primary, [GcodeDriverSolutions.java](https://github.com/openpnp/openpnp/blob/main/src/main/java/org/openpnp/machine/reference/solutions/GcodeDriverSolutions.java)]. **Gotcha:** our firmware sometimes sends the `ok` for `G4` while still in `Run` ([machine.md](../machine.md)), so OpenPnP would think moves are done too early unless we customise that command *(inference)*.
- **Cameras:** OpenCV, OpenPnpCapture (UVC), GStreamer, MJPEG, ONVIF, image/simulated and switcher cameras [primary, [camera classes](https://github.com/openpnp/openpnp/tree/main/src/main/java/org/openpnp/machine/reference/camera)]. **No gphoto2.**
- **Board locating:** two fiducials give "a board's location, rotation, and a single average axis scaling difference". Three give separate X/Y scale and non-squareness, and more than three are averaged. Fiducials are expected to be round, and are found as circles of the pad diameter within a "Max. Distance" [primary, [wiki: Fiducials](https://github.com/openpnp/openpnp/wiki/Fiducials)].
- **Camera calibration:** "Advanced Camera Calibration" corrects "barrel/pincushion and tangential distortion". It reports units-per-pixel and how it varies with Z, plus the camera mounting error, using calibration fiducials [primary, [wiki: Advanced Camera Calibration](https://github.com/openpnp/openpnp/wiki/Advanced-Camera-Calibration)].
- **Fit:** OpenPnP is a Java GUI built for pick-and-place, not something to run our scans. The useful idea is the fiducial math: two or three known marks on the bed or board give offset, rotation and scale, which addresses our 0.5-3 mm stage-scale error *(inference)*.

### 1.5 IRIS (bunnie Huang): chip imaging on a Jubilee

- **Repos:**
  - [bunnie/iris-stitcher](https://github.com/bunnie/iris-stitcher), **GPL-3.0**, last commit 2025-03-24;
  - [bunnie/jubiris](https://github.com/bunnie/jubiris) (control software), **GPL-3.0**, last commit 2025-03-07. It drives a Duet3 (RepRapFirmware) over `serial.Serial(port, 115200)` and a Touptek camera [primary, [midi-ctrl/jubilee.py](https://github.com/bunnie/jubiris/blob/main/midi-ctrl/jubilee.py), repo tree].
- **Stitching:** the stitcher is custom: translation only, OpenCV template matching on Gaussian-filtered Laplacian images, then an MSE refinement and manual review of flagged tiles. Final blending uses OpenCV's MultiBandBlender. bunnie wrote it from scratch because panorama tools' feature matching struggles with "large, repetitive arrays", and their blending hides misalignments of a few pixels [primary, author's blog: [Automated stitching of chip images, 2024](https://www.bunniestudios.com/blog/2024/automated-stitching-of-chip-images/)].
- **Autofocus:** variance of the Laplacian with a curve fit over the last five points, a piezo for fine Z, and a focus plane taken from three operator-picked corner points [primary, author's blog: [Control and autofocus software, 2024](https://www.bunniestudios.com/blog/2024/control-and-autofocus-software-for-chip-level-microscopy/)].
- **Fit:** no GRBL and no DSLR. It is a useful design reference that reaches the same conclusions we did: start from stage positions, refine on edges, and treat focus as a plane.

### 1.6 Micro-Manager

- **DSLR:** the `SimpleCam` device adapter (LGPL-3.0) does "image capture using libgphoto2" [primary, [DeviceAdapters/SimpleCam/README.txt](https://github.com/micro-manager/mmCoreAndDevices/tree/main/DeviceAdapters/SimpleCam)]. Its last change was 2026-02-19.
- **Motion:** there is a Marlin-style stage, `EnderscopeStage` (added 2026-05), which uses `G0`/`M400`/`M114` [primary, [EnderscopeStage README](https://github.com/micro-manager/mmCoreAndDevices/tree/main/DeviceAdapters/EnderscopeStage)], and a RAMPS-based `CNCMicroscope` adapter. **No GRBL adapter turned up** in the DeviceAdapters list. GRBL doesn't implement `M400`/`M114` the way Marlin does *(inference)*.
- **Fit:** low. It is a heavy Java GUI stack, and we would need to write a GRBL adapter.

### 1.7 3D printer as stage, and PCB scanning

- **MarlinScope** ([dansteingart/marlinscope](https://github.com/dansteingart/marlinscope), no licence, last push 2025-10-29): a Node web app that drives a Marlin printer over serial and a V4L2 USB microscope through ustreamer [primary, README]. No DSLR, no stitching pipeline.
- **Enderscope / enderscopy** ([mutterer/enderscopy](https://github.com/mutterer/enderscopy), MIT, last push 2026-09-12; SoftwareX paper): Ender 3 plus Raspberry Pi camera, controlled from Jupyter notebooks, with scan patterns and simple autofocus [primary, README and repo tree].
- **Hackaday.io "Motorized Microscope from a 3D Printer"** (Feb 2026): Marlin plus Micro-Manager and a FLIR Flea3. Focus stacking is done in Photoshop and stitching in Microsoft ICE, both by hand [community, [hackaday.io/project/205075](https://hackaday.io/project/205075-motorized-microscope-from-a-3d-printer)].
- **ImSwitch (openUC2)** ([openUC2/ImSwitch](https://github.com/openUC2/ImSwitch), GPL-3.0, very active): it has a frontend API to run ASHLAR stitching. Its tree contains no GRBL or gphoto2 managers. Its stage managers cover ESP32 (UC2 firmware), REST, CANopen, steppers and Micro-Manager core [primary, repo tree under `imswitch/imcontrol/model/managers`].
- **focus-bracketing** ([FabianReister/focus-bracketing](https://github.com/FabianReister/focus-bracketing), MIT, last push 2022-08-07): gphoto2 focus bracketing with the camera's own focus, then `align_image_stack -m` and `enfuse ... --hard-mask --gray-projector=l-star` [primary, README]. No stage.
- **PCB scanning specifically:** no maintained open-source "CNC + camera PCB scanner" with stitching was found. Hackaday coverage and comments point to flatbed scanners, or note that Hugin "really expects the camera to pivot" [community, search results only, threads not opened]. One newer browser tool, PCB ReTrace on Hackaday.io, was found by search but not checked.
- **Our camera is supported by libgphoto2:** `{"Canon:EOS 200D", 0x04a9, 0x32cc, PTP_CAP|PTP_CAP_PREVIEW}` [primary, [camlibs/ptp2/library.c](https://github.com/gphoto/libgphoto2/blob/master/camlibs/ptp2/library.c)]. libgphoto2 v2.5.34 came out 2026-05-30, and python-gphoto2 2.6.4 on 2026-06-09.

### 1.8 End-to-end comparison

| Project | Licence | Last activity (checked 2026-12-14) | GRBL over serial | DSLR / gphoto2 | Would replace | Fit for us |
|---|---|---|---|---|---|---|
| pyuscope | BSD-2 | commit 2026-11-28; tag v4.5.0 (2024-01) | **Yes** (`grbl.py`, PROVer v2 config) | **No** (GStreamer, Touptek, V4L2, Pi) | all three scripts | Medium-low: camera plugin needed, settings and homing gotchas |
| OpenFlexure server v3 | GPL-3.0 | commit 2026-12-11; v3.0.0-beta1 (2026-09) | No (Sangaboard only) | No (Pi camera, OpenCV) | nothing directly | Low (ideas only) |
| openflexure-stitching | LGPL-3.0+ | commit 2026-12-07; v0.3.1 (2026-08) | n/a | n/a (any JPEG) | `mosaic.py` | **High** |
| scAnt | MIT | commit 2026-03-09; V_1.3.0 (2024-04) | No (Pololu Tic) | Windows only (digiCamControl) | nothing | Low |
| OpenPnP | GPL-3.0 | release 2.6 (2026-03) | Yes (`G4 P0` completion, breaks on our firmware) | No | board finding | Low (ideas only) |
| IRIS (bunnie) | GPL-3.0 | 2025-03 | No (Duet3 / RRF) | No (Touptek) | nothing | Low (design reference) |
| Micro-Manager | LGPL (SimpleCam) | SimpleCam 2026-02 | No adapter found | **Yes** (SimpleCam, libgphoto2) | capture GUI | Low |
| MarlinScope / Enderscope | none / MIT | 2025-10 / 2026-09 | Marlin, not GRBL | No | nothing | Low |
| xystitch | **none** | 2024-04 | n/a | n/a | `mosaic.py` (Hugin) | Low |

## 2. Tile stitchers that use stage positions or a grid

| Tool | Licence, last release | Uses stage positions? | Input it needs | RGB 24 MP tiles | Blending | Fit for ~130 DSLR tiles |
|---|---|---|---|---|---|---|
| **openflexure-stitching** | LGPL-3.0+, v0.3.1 (2026-08-24) | **Yes** (EXIF or file name, `--csm-matrix`) | folder of JPEGs named `image_X_Y.jpg` (integers) | yes (pyvips) | none: nearest tile centre (Voronoi) | **High**: same algorithm as ours, maintained |
| **Fiji Grid/Collection** | GPL-2.0, Stitching 3.1.10 (2026-06-21) | **Yes** (`TileConfiguration.txt`, pixel coordinates) | tiles + config file | RGB becomes an 8-bit composite (pyuscope converts back with "Stack to RGB") | linear blend, average, median, max, min, or none | **High-medium**: needs Fiji/Java; macro already written in pyuscope |
| ASHLAR | MIT, v1.20.0 (2026-04-22) | From BioFormats metadata only; plain files are grid-only | OME-TIFF or vendor files; or `fileseries\|...` / `filepattern\|...` with overlap and pixel size | JPEG channels read as 3 channels; aligns on one | distance-weighted linear blend | Medium-low |
| MIST (Java plugin; Python `mist-stitching` 1.0.0) | NIST public domain; Python branch commit 2026-07-28 | No, grid only, with a stage model | `img_r{rrr}_c{ccc}` or sequential names, grid width and height | not checked | assembles from translations | Low-medium |
| m2stitch | MIT, v0.7.2 (2026-01-29) | Yes, `position_initial_guess` (px) | numpy `(N,H,W)` array (grayscale) + rows/cols | convert to gray | **none** (positions only) | Medium: drop-in for our refine step only |
| BigStitcher | GPL-2.0, 3.1.2 (2026-11) | Yes (metadata or tile config) | BDV XML + HDF5 | not documented | several | Low (built for huge 3D) |
| multiview-stitcher | BSD-3, v0.1.65 (2026-11-30) | Yes (translations per tile) | xarray/dask arrays | yes (channels) | weighted fusion | Medium (slow for "more than hundreds" of tiles) |
| Hugin (+ xystitch) | GPL, Hugin 2026.0.0 (2026-11-18) | Optional (xystitch builds a .pto grid) | `.pto` project, feature control points | yes | enblend seams | Low-medium (parallax caveat) |
| OpenStitching (OpenCV Stitcher) | Apache-2.0, v0.7.0 (2026-09) | No (features only, `--affine`) | images | yes | multiband | Low |

Details and sources:

- **openflexure-stitching:** see 1.2.
  - Its correlations run at full resolution by default (`resize` 1.0). For 24 MP tiles, try `resize` 0.25-0.5 first *(inference)*.
  - The JPEG writer caps each side at 65,500 px (`JPEG_MAX_DIMENSION` in [`vips_stitch.py`](https://gitlab.com/openflexure/openflexure-stitching/-/blob/main/src/openflexure_stitching/stitching/vips_stitch.py)). A full-resolution mosaic of the GPU card would be about 50,500 x 23,750 px (202 mm / 4 µm), so it fits. Still, a 1.2-gigapixel JPEG is awkward to work with, and DZI or pyramidal TIFF is the better output *(inference)*.
- **Fiji Grid/Collection stitching** (Preibisch, Saalfeld, Tomancak, *Bioinformatics* 2009):
  - `TileConfiguration.txt` "specifies the filenames as well as the approximate position of each tile in pixel coordinates". Overlap computation refines those positions, and it can be turned off.
  - Bad links are dropped by a regression threshold ("typical values for a good registration are over 0.7"), a max/avg displacement threshold and an absolute displacement threshold.
  - Fusion options: linear blending, average, median, max, min, overlay, or "do not fuse".
  - Pairwise stitching notes that "RGB input images will be converted into 8-Bit composite images". The plugin is "completely macro-scriptable" [primary, [imagej.net/plugins/image-stitching](https://imagej.net/plugins/image-stitching)].
  - Maintenance: [fiji/Stitching](https://github.com/fiji/Stitching) 3.1.10 (2026-06-21) only moved to pom-scijava 44 and Java 21, and the last functional merge was 2023-09. It is mature and has little new development.
  - *Inference:* running it with "Do not fuse images" gives refined positions in `TileConfiguration.registered.txt`, which our own parallax-aware seam blend could then use.
- **ASHLAR:**
  - The README says it reads "BioFormats-supported microscope vendor file formats as well as a directory of plain TIFF files" and writes pyramidal OME-TIFF [primary, [README](https://github.com/labsyspharm/ashlar/blob/master/README.md)].
  - The plain-file readers synthesise the positions as `[row, col] * tile_size * (1 - overlap)`, so **plain tiles get grid positions, not stage positions**. Real stage coordinates come only from BioFormats metadata [primary, [fileseries.py](https://github.com/labsyspharm/ashlar/blob/master/ashlar/fileseries.py), [reg.py](https://github.com/labsyspharm/ashlar/blob/master/ashlar/reg.py)].
  - Alignment uses neighbour-pair registration, a permutation-test error threshold and a spanning tree, with `--maximum-shift` defaulting to **15 µm**; that would need raising a lot for our errors. Pasting uses `pastefunc_blend` ("Linear blend based on distance to unfilled space") [primary, reg.py, [utils.py](https://github.com/labsyspharm/ashlar/blob/master/ashlar/utils.py)].
  - *Inference:* we could write a multi-series OME-TIFF with `PositionX/Y` per plane to give ASHLAR real positions, but it is built for fluorescence whole-slide images. Its OME-TIFF output stores RGB as three separate channels, which ordinary image viewers don't show as colour.
- **MIST:** the original is a Fiji plugin. A Python port now lives on the `python` branch and on PyPI as `mist-stitching` (1.0.0, 2025-08-15). It needs `--grid-width/--grid-height`, `--filename-pattern-type ROWCOL|SEQUENTIAL`, `--stage-repeatability` (pixels) and the expected overlap [primary, [MIST python README](https://github.com/usnistgov/MIST/tree/python); licence: [LICENSE.txt](https://github.com/usnistgov/MIST/blob/master/LICENSE.txt), "not subject to copyright protection within the United States"]. Reference: Chalfoun et al., *Sci. Rep.* 7:4988 (2017). It is grid-only and has no input for measured positions.
- **m2stitch:** an "unofficial implementation of MIST" for "tiled microscope images on a regular grid". `stitch_images(images, rows, cols, position_initial_guess=..., overlap_diff_threshold=10, ...)` returns a dataframe of positions only. `overlap_diff_threshold` is a "percentage of the image size", and our 3 mm error is about 13% of a 23.6 mm frame, so it would need raising. The code asserts `pos_shape[1] == images.ndim - 1`, so the tiles must be 2D grayscale [primary, [stitching.py](https://github.com/yfukai/m2stitch/blob/master/src/m2stitch/stitching.py), [LICENSE.rst](https://github.com/yfukai/m2stitch/blob/master/LICENSE.rst) MIT].
- **BigStitcher:** projects are BigDataViewer XML with HDF5. Tile locations come from metadata or "a tile configuration file". It is macro-scriptable. The docs don't cover RGB input [primary, [imagej.net/plugins/bigstitcher](https://imagej.net/plugins/bigstitcher/)]. It is overkill for 2D.
- **multiview-stitcher:** a Python, BigStitcher-like toolbox. The README's known limitations say "more than hundreds" of tiles "works but can be slow during registration" [primary, [README](https://github.com/multiview-stitcher/multiview-stitcher/blob/main/README.md)].
- **Hugin:** its mosaic model adds TrX/TrY/TrZ camera translation. Because it projects onto a flat plane, "there will be miss-fit when this assumption is not true for the real-world subject" [primary, [Hugin manual: Stitching a photo-mosaic](https://hugin.sourceforge.io/docs/manual/Stitching_a_photo-mosaic.html)]. That matters for tall parts on a GPU card. Hugin 2026.0.0 was released 2026-11-18 [primary, [SourceForge files](https://sourceforge.net/projects/hugin/files/hugin/)].

## 3. Focus-stacking tools

| Tool | Licence, cost | Latest version | Linux CLI | CPU / GPU | Notes |
|---|---|---|---|---|---|
| **enfuse** (enblend-enfuse) | GPL-2.0, free | **4.2, 2016-03-29** (no newer upstream release) | Yes (`apt install enfuse`) | CPU; Debian builds with `--enable-openmp` | What we, pyuscope and scAnt all use |
| **focus-stack** (PetteriAimonen) | MIT, free | **1.5, 2026-01-11** | Yes (.deb/AppImage on GitHub; not in Debian) | CPU; optional OpenCL | About 100 MB RAM per MP with defaults |
| **Zerene Stacker** | Proprietary: Student $39, Personal $89, Prosumer $189, Professional $289; 30-day full trial | T2026-05-04 | Linux x86-64 and ARM builds; XML "Batch API" | Java (CPU) | PMax/DMap methods; GUI-based launch |
| **Helicon Focus** | Proprietary: Lite $30/yr or $115, Pro $55/yr or $200, Premium $65/yr or $240 | 8.3.11 (2026-02-16, per Wikipedia) | **No Linux build** (Windows/macOS) | GPU (OpenCL) in Pro | CLI exists (`HeliconFocus.exe -silent ...`) |

- **enfuse:**
  - The last upstream release is 4.2; the SourceForge files are dated 2016-03-29 [primary, [SourceForge files](https://sourceforge.net/projects/enblend/files/enblend-enfuse/)]. Debian still packages it (4.2-11) and configures it with `--enable-openmp` [primary, [debian/rules](https://sources.debian.org/src/enblend-enfuse/4.2-11/debian/rules/)].
  - Hugin's manual says the hard-mask option "improves the sharpness of focus stacks considerably" and suggests contrast window sizes of 3-7 for focus stacks [primary, [Hugin manual: Enfuse](https://hugin.sourceforge.io/docs/manual/Enfuse.html)]. Our `stack.py` uses `--contrast-window-size=9`.
  - It is unmaintained but stable. Alignment comes from Hugin's `align_image_stack`, which is part of the actively released Hugin.
- **focus-stack:**
  - The merge uses complex wavelets (Forster et al., EPFL). Alignment uses OpenCV `findTransformECC`, matching each image to its neighbour by default, and corrects scale, shift, rotation and exposure differences [primary, [docs/Algorithms.md](https://github.com/PetteriAimonen/focus-stack/blob/master/docs/Algorithms.md)].
  - It merges in grayscale (a PCA projection), then reassigns colour by picking the stack pixel that best matches. The docs admit "trouble with halo effects" (Algorithms.md).
  - Options include `--depthmap`, `--threads`, `--batchsize`, `--no-opencl` and `--wait-images` (process while capture is still running). Memory: "approximately 100 MB of RAM is required per 1 megapixel", so about 2.4 GB for one 24 MP stack [primary, [README](https://github.com/PetteriAimonen/focus-stack/blob/master/README.md)].
  - Release 1.5 (2026-01-11) mainly bumped the Ubuntu version in the release workflow; its assets are still named `focus-stack_1.3-42-...`. *(Development is slow but alive.)*
  - **Community comparison** with enfuse [community, [pixls.us thread, Mar-Apr 2022](https://discuss.pixls.us/t/macrofusion-rewritten-in-tkinter/30118)]:
    - Speed: about 11 s for 23 images on a desktop GPU.
    - Alignment: better than `align_image_stack`, which "failed horribly" on some stacks.
    - Quality: less contrast and detail than enfuse, and one microscope stack came out with ghosting or halos that enfuse avoided.
  - No benchmark of the two on the same hardware was found. Our box has no GPU, so focus-stack's speed advantage there is unknown.
- **Zerene Stacker:**
  - The download page lists 64-bit Linux builds for Intel/AMD and ARM, version "T2026-05-04-0750 (May 4, 2026)" [primary, [downloads](https://zerenesystems.com/cms/stacker/softwaredownloads)].
  - Prices: Professional $289, Prosumer $189, Personal $89, Student $39. "The 30-day free trial is fully functional and has no restrictions" [primary, [purchasing](https://www.zerenesystems.com/cms/stacker/docs/purchasing)].
  - Scripting: the Batch API runs XML scripts through the Java GUI class with `-noSplashScreen -exitOnBatchScriptCompletion -runMinimized` [primary, [batch API](https://www.zerenesystems.com/cms/stacker/docs/batchapi)].
  - Not verified: whether the Batch API needs a particular edition, and whether it runs without a display. On the headless computer the camera and the CNC are plugged into, it would probably need Xvfb *(inference)*.
- **Helicon Focus:**
  - Prices are from [primary, [licensing page](https://www.heliconsoft.com/helicon-focus-versions-licensing/)]; that page's layout was garbled, so I matched prices to editions by column order.
  - Command line: "Helicon Focus can be called from other programs using command line parameters", and the help lists CLI as a Lite feature [primary, [Helicon Focus help](https://www.heliconsoft.com/focus/help/english/HeliconFocus.html)].
  - Platforms: Windows and Mac OS X only [secondary, [Wikipedia](https://en.wikipedia.org/wiki/Helicon_Focus)]. The heliconsoft download page returned 404/failed, so the absence of a Linux build is not confirmed on the vendor site.
- **What to tune in our current recipe**, taken from the projects above:
  - scAnt adds `--contrast-edge-scale=1` (Laplacian-of-Gaussian edges) and `align_image_stack -c 200` (more control points).
  - pyuscope adds `-l` (assume a linear input) and optional `-x -y` for the image-centre shift.

## 4. Autofocus and board / object finding in these projects

| Approach | Used by | How | Relevance to us |
|---|---|---|---|
| Contrast Z sweep (variance of Laplacian) | pyuscope, IRIS, scAnt (rejecting blurred frames), MicroScan | Score a centre crop; coarse then fine sweep (pyuscope ±3 steps); IRIS fits a curve to the last 5 points | Same as our live-view Z sweep; adding a curve fit gives sub-step focus |
| JPEG size as sharpness | OpenFlexure | MJPEG frame size recorded while Z moves continuously | Cheap with gphoto2 live view (preview frames are JPEGs) *(inference)* |
| Focus plane from 3 points | pyuscope XY3P, IRIS | Autofocus 3 corners, then interpolate Z over the scan | Fixes the "focus 1.75 mm too low" type of error across a tilted or warped board |
| Sample vs background classifier | OpenFlexure (`background_detect` + SmartSpiral), pyuscope (`die_finder`) | Compare colour/texture with a known background, walk the edges | Our live-view edge finder does the same job |
| Fiducials | OpenPnP | 2 marks give offset, rotation and mean scale; 3 or more add X/Y scale and squareness | Calibrate stage scale over a long baseline; locate a board repeatably |
| Dead-reckoning overview | pyuscope `minimap` | Low-res frames pasted at stage positions, "No registration is done" | A quick preview before the full shoot |

Sources: pyuscope [autofocus.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/imager/autofocus.py), [xy3p.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/planner/xy3p.py), [minimap.py](https://github.com/Labsmore/pyuscope/blob/main/uscope/minimap.py); OpenFlexure [autofocus.py](https://gitlab.com/openflexure/openflexure-microscope-server/-/blob/v3/src/openflexure_microscope_server/things/autofocus.py); IRIS [blog](https://www.bunniestudios.com/blog/2024/control-and-autofocus-software-for-chip-level-microscopy/); scAnt [processStack.py](https://github.com/evo-biomech/scAnt/blob/master/processStack.py); MicroScan (custom Teensy firmware, not GRBL) [primary, [README](https://github.com/larrylart/MicroScanner)]; OpenPnP [Fiducials](https://github.com/openpnp/openpnp/wiki/Fiducials). All [primary].

**Aperture and step size (inference plus a Zerene table):**
- At 1:1 on extension tubes, Zerene's table gives a DOF of 0.28 mm at f/5.6, 0.56 mm at f/8, 1.1 mm at f/11 and 2.3 mm at f/16. f/11 and f/16 are in italics ("should be avoided if possible", due to diffraction), and for APS-C it suggests picking near the middle of the bold range (f/4-f/8). It also notes that "many people like to use about 0.7 times the values given" as the step [primary, [Zerene DOF table](https://zerenesystems.com/cms/stacker/docs/tables/macromicrodof)].
- *Inference:* at 1:1 the effective aperture is N(1+m) = f/32 when the lens is set to f/16. The Airy disk diameter is then about 2.44 × 0.55 µm × 32 ≈ 43 µm, roughly 11 of our 4 µm pixels. At f/8, the ~0.4 mm step and ~13 slices for 5 mm of relief would take more shots but give visibly sharper tiles. Not tested.

## 5. What each candidate would replace in our pipeline

- **`grid_shoot.py`** (GRBL motion, gphoto2 capture, edge finder, calibration): nothing replaces it as a whole. pyuscope would, only after writing a gphoto2 imager and a 3030-PROVer MAX stage config. Worth borrowing:
  - pyuscope's backlash-compensated approach and its fiducial-based scale and backlash calibrations, for our 0.5-3 mm position errors;
  - XY3P/IRIS-style 3-point focus planes.
- **`stack.py`** (align_image_stack + enfuse): this is already the community standard. Swap the engine for `focus-stack` only if an A/B test on our tiles favours it. Zerene is the paid option if quality matters more than automation.
- **`mosaic.py`** (place by stage, phase-correlation refinement, weighted least squares, seam blend): **openflexure-stitching** does the same thing, better engineered: thresholded least squares, caching, pyvips output. **Fiji Grid/Collection** is the established alternative (TileConfiguration from `tiles.json`). Our soft "deepest inside" seam is a small edge over OpenFlexure's hard nearest-centre seam on tall parts *(inference)*.

## 6. Recommendation

**Adopt:**
1. **openflexure-stitching for mosaic refinement and output.** Effort: about half a day *(inference)*.
   - Export tiles as `image_<x_um>_<y_um>.jpg` (symlinks are fine) and pass `--csm-matrix` derived from `px_per_mm`.
   - Run `openflexure-stitching DIR --formats DZI TIFF`, then compare against our current 130-tile GPU mosaic.
   - Why: it is the same method as ours, plus automatic outlier rejection, caching (useful for re-runs and live stitching during a shoot), memory-efficient gigapixel output, and a team maintaining it (commits in Dec 2026).
   - Keep our `mosaic.py` seam blend as a fallback for tall-part parallax if OpenFlexure's hard seams look worse.
2. **A focus-stack vs enfuse A/B on 5-10 representative tiles.** Effort: 1-2 hours.
   - Install the GitHub .deb or AppImage, or build it against `libopencv-dev`.
   - Run with `--threads` sized to the 28 cores and about 2.4 GB of RAM per concurrent 24 MP stack.
   - Judge halos around tall parts and edge detail. Keep whichever wins, with enfuse as the default until then.
   - Optionally run the Zerene 30-day trial (Linux build) on the same tiles as a quality ceiling. Effort: about 1 hour plus Xvfb if we script it.
3. **Optional: a Fiji Grid/Collection cross-check.** Effort: about half a day including the Fiji install.
   - Reuse pyuscope's headless macro pattern (`fiji_stitch.py`) with "Positions from file".
   - Useful as a second opinion on positions: run with "Do not fuse", then blend with our seam code.

**Keep ours:**
- `grid_shoot.py`. It is the only code that handles our exact combination: a vendor GRBL ARM32 firmware that sends an early `ok` and needs a soft reset on connect, plus gphoto2 and a 1.3 s exposure. pyuscope's GRBL HAL is the nearest substitute. It would need a stage config with no `grbl.settings` (otherwise it rewrites our `$$`) and `limit_switches: false`, plus a new gphoto2 imager plugin and checks for at-target moves. **Effort: several days to a week**, and the return is mostly GUI and planner features we don't need *(inference)*.
- **Improve it with borrowed ideas:**
  - approach every tile from the same direction (backlash);
  - calibrate scale over a longer baseline, or with 2-3 fiducial marks (OpenPnP math);
  - add a 3-point focus plane;
  - consider f/5.6-f/8 with finer Z steps instead of f/16.
  Each is a few hours.

**Don't adopt:**
- scAnt: Pololu Tic motion, DSLR on Windows only.
- OpenFlexure server: Sangaboard and Pi camera only.
- OpenPnP: its GRBL `G4 P0` completion clashes with our firmware.
- Micro-Manager: no GRBL adapter.
- ASHLAR and MIST: grid-only for plain images, and built for fluorescence.
- BigStitcher: 3D lightsheet scale.
- Helicon: no Linux build.

## Open questions

- **Not verified by running anything.** Every fit judgement comes from reading code and docs; nothing was installed or run on the computer the camera and the CNC are plugged into.
- **Zerene:** whether the Batch API is limited to some editions, and whether it runs without a display. The docs pages don't say.
- **Helicon:** the vendor's download page failed to load (404). "No Linux build" rests on Wikipedia and on the help pages showing only `.exe` examples.
- **focus-stack vs enfuse speed** on a CPU-only 28-thread box with 24 MP JPEGs: no benchmark found. The community reports are GPU timings and mixed on quality.
- **openflexure-stitching with 6000x4000 tiles:** the README says it targets OpenFlexure images; its memory and time on 130 x 24 MP tiles at `resize` 1.0 are unknown. Its hard nearest-centre seam has not been compared with our soft seam on tall parts.
- **pyuscope on our firmware:** whether `wait_idle()` can return before a jog actually starts on the ARM32 firmware, and whether `reset_probe()` behaves on a board that sends no banner on connect. Both are open; the code suggests the `?` probe works without a banner.
- **No primary source found for a maintained open-source "PCB scanner"** built from a CNC and a camera. Hackaday and dpreview threads were found only through search; dpreview returned 403.
- **GIGAmacro** (the commercial DSLR stack-and-stitch gantry) was not researched beyond search summaries, so it is left out.
