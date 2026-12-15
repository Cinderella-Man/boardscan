# From board scans to KiCad: PCB reverse engineering with the boardscan rig

Date researched: 2026-12-15

Source labels: unlabelled links are primary (official docs, source code and READMEs, papers, a project author's own repo). **[secondary]** = practitioner write-ups, press, vendor pages. **[community]** = forums and Q&A. *Inference* marks my own reasoning or arithmetic, not something a source states. Repo dates were read from the GitHub and GitLab APIs on 2026-12-15.

Setup assumed: stitched, focus-stacked scans of both sides of a GP106-class graphics card (about 200 × 111 mm) at about 4 µm per pixel, with positions known in board millimetres. There is also a depth-from-focus height map (about 1 mm cells, 0-10 mm). The light is one fixed diffuse side lamp; the mask is black, traces show only faintly through it, and the silkscreen designators are legible. The board probably has 6+ layers, and the GPU and GDDR5 chips are BGAs. Capture and image quality are covered in [prior-art.md](prior-art.md) and [image-quality.md](image-quality.md). **KiCad 10 is the current release** (10.0.0 tagged 2026-03-19, 10.0.9 on 2026-12-11, [tags](https://gitlab.com/kicad/code/kicad/-/tags)), so this note describes 10.x and says where 9.x differs.

**Numbers worth knowing:**

| | Size | At our 4 µm/px |
|---|---|---|
| 3 mil trace, "standard" fabrication ([Grand 2014](https://www.usenix.org/system/files/conference/woot14/woot14-grand.pdf)) | 76 µm | 19 px |
| 8 mil mechanical drill (same source) | 0.2 mm | 50 px |
| 0402 (1005 metric) chip | 1.0 × 0.5 mm | 250 × 125 px |
| PCIe x16 gold fingers, KiCad `BUS_PCIexpress_x16` ([footprint](https://gitlab.com/kicad/libraries/kicad-footprints/-/blob/master/Connector_PCBEdge.pretty/BUS_PCIexpress_x16.kicad_mod)) | 1.00 mm pitch, 83 mm first to last pad, on F.Cu and B.Cu | 20,750 px span |
| Whole-board DSLR photos in the RE literature | 85-114 µm/px (§5) | we are 20-28× finer |
| X-ray CT of PCBs ([Botero et al. 2021](https://arxiv.org/abs/2002.04210), Table 3) | 10-50 µm | — |

## Top recommendations (ordered by expected payoff for this setup)

1. **Build a "placement board" in KiCad 10 first.** It should have an Edge.Cuts outline from the scan, the mounting holes, the PCIe x16 edge footprint and both scans as reference images. Then add footprints from KiCad's official library at detected positions, named by OCR'd designators. At our resolution this is the part that works reliably, and it yields a measurable model of the card and a BOM skeleton. See §7a.
2. **Use the PCIe fingers and the through-holes as ground truth.** The 1.00 mm pitch over 83 mm checks each mosaic's global scale. The fingers (on both sides) and the plated holes give the mirror transform that registers top to bottom. See §6c.
3. **Map the vias and test through-vias**: a via that appears at the same registered spot on both sides goes through the board. This is cheap, and it is the only inner-layer information optics can give. See §6b.
4. **Fix the light before trying automatic trace extraction.** Under black mask, traces show only as faint relief. Test one region lit from four directions, or under cross-polarised light, before writing segmentation code. See §6e.
5. **Write geometry into KiCad by script, not by bitmap import.** In 10.x the standalone SWIG `pcbnew` module still works but goes away in KiCad 11. `kicad-python` needs a running GUI until KiCad 11. Writing `.kicad_pcb` s-expressions directly is a third option. See §3d.
6. **For connectivity that matters, measure it.** A spring-loaded probe on the CNC, plus fixed leads into a PCIe socket and onto the rails, finds real nets through the inner layers for every exposed pad. The touch rig in [stylus-finger.md](stylus-finger.md) already solves the compliance problem. See §7d.
7. **Expect a netlist, not a readable schematic.** KiCad cannot make a schematic from a board. Use PCB ReTrace, cm68's PCB Tracer, SKiDL's `generate_schematic()`, or KiCad's back-annotation, which labels unwired pins. See §3e and §6f.
8. **Don't plan on full inner-layer copper or BGA ball nets for this card.** It would take CT in about a hundred ~10 µm fields, or sanding the card away. See §7e.

## 1. How hard is it?

*Inference, from §3-6:*
- **Outline, holes, footprint placement and designators: easy to moderate.** Days of scripting plus manual review; our resolution is far beyond what published optical pipelines used.
- **Outer-layer copper and vias: moderate to hard.** The geometry is resolvable (a 3 mil trace is 19 px). The problem is contrast under black mask, and everything hidden under parts.
- **Inner layers, buried vias, BGA fan-out: hard.** Optics alone can't do it. The routes are X-ray CT, destructive delayering, or electrical probing.
- **Schematic: hardest.** Every open tool that generates one produces a first draft; a readable GPU schematic is manual, expert work.

A hobbyist has done the full job on a 10-layer board. For the Raspberry Pi CM5, the author desoldered everything, then "sanded down the board one layer at a time, imaging each with a flatbed scanner at 9600 DPI" (≈2.6 µm/px, *inference*). He traced each layer in KiCad over embedded images. The result is a full KiCad schematic and layout, which he says is not fabricable or 100% faithful ([schlae/cm5-reveng](https://github.com/schlae/cm5-reveng), Aug 2025, no licence file). That is the realistic ceiling: a sacrificed board and a lot of manual tracing.

## 2. CERN OHWR `cern-kicad-libs`: what it is, and does it help?

- **What it is:** CERN's component libraries, "automatically converting the original Altium Designer source libraries ... using `kicad-cli` every night". They contain symbols and footprints, but no 3D models or datasheets. They are generated with KiCad 9.x and also work with 10.x ([README](https://gitlab.com/ohwr/cern-kicad-libs/-/blob/master/README.md)).
- **Format:** a KiCad *database library* (`CERN.sqlite` plus `.kicad_dbl`), which needs an SQLite ODBC driver.
- **Size**, counted on 2026-12-15: 24,553 parts in 55 tables and about 9,480 footprints. Each row is one manufacturer part number, with `Case`, `ComponentHeight`, `Manufacturer Part Number` and `LibFootprint` columns.
- **Licence and activity:** CERN-OHL-P-2.0 (permissive). The GitLab project was created 2026-01-06 and gets nightly commits (latest 2026-12-15).
- **Does it help? A little.**
  - It is built for *designing* boards from CERN-stocked parts, not for recognising them.
  - Nothing is GPU-specific: "GDDR" matches 0 parts, and "NVIDIA" matches only Jetson connectors.
  - It does have PCIe card-edge footprints (x1-x16) and HDMI and Mini-DisplayPort receptacles.
  - For generic passives, BGAs and edge fingers, KiCad's official libraries are the natural source.
  - One real use *(inference)*: query the SQLite file offline. Filtering on case size plus `ComponentHeight` from our height map gives a shortlist of MPNs and ready footprints for tall inductors and connectors.

## 3. KiCad's own building blocks

### 3a. Reference images in the PCB editor (the manual-tracing workhorse)

- **History:** KiCad 7.0 (Feb 2023) added "Background Bitmaps" so that traces and footprints "can be copied easily from some original reference PCB or footprint being reverse engineered" ([7.0 release notes](https://www.kicad.org/blog/2023/02/Version-7.0.0-Released/)).
- **What the [10.0 manual](https://docs.kicad.org/10.0/en/pcbnew/pcbnew.html#pcb-reference-images) says:**
  - The image can be dragged with five handles; the corner handles scale it around a movable reference point.
  - The properties dialog sets Position X/Y and Height/Width/Scale (proportions locked).
  - Each image belongs to a layer and hides with it, opacity is set in the Appearance panel, and images are never plotted.
- **From the source:**
  - Rotation snaps to 90° steps ([reference_image.cpp](https://gitlab.com/kicad/code/kicad/-/blob/10.0.9/common/reference_image.cpp)). So rotate and mirror *before* import.
  - Size comes from the PNG's resolution metadata, defaulting to 300 PPI ([bitmap_base.cpp](https://gitlab.com/kicad/code/kicad/-/blob/10.0.9/common/bitmap_base.cpp)).
  - The image is stored inside the `.kicad_pcb` as base64 PNG with `(at x y)`, `(scale)` and `(layer)` ([file format, "Images"](https://dev-docs.kicad.org/en/file-formats/sexpr-intro/)). A script can therefore place pre-aligned tiles exactly.
- *Inference, practice:*
  - Write PNGs at 25.4 mm / pixel size (6350 PPI at 4 µm/px), so scale 1 is true size, and check it with the measure tool against the PCIe fingers.
  - A full side at 4 µm is about 1.5 GP, roughly 4.5 GB raw: use a 20 µm/px overview (about 10,000 × 5,500 px) plus full-resolution crops of the area being traced.
  - Put the top scan on F.Fab and the mirrored bottom scan on B.Fab. "Flip board view" then shows the underside as photographed.

### 3b. Image Converter (`bitmap2component`)

- **What it does:** it binarises the image with one global threshold (plus "negative") and traces it with potrace ([10.0.9 source](https://gitlab.com/kicad/code/kicad/-/tree/10.0.9/bitmap2component)).
- **Outputs:** a symbol, a footprint, PostScript or a drawing sheet. Footprint polygons go on one of F.Cu, F.Silkscreen, F.Mask, four User layers or F.Fab ([bitmap2cmp_panel.cpp](https://gitlab.com/kicad/code/kicad/-/blob/10.0.9/bitmap2component/bitmap2cmp_panel.cpp)).
- *Inference*: it is a logo tool. On our scans it would give netless filled polygons inside one footprint, with no tracks, vias or nets. It would also need a clean binary copper mask, which one threshold can't produce under black mask.

### 3c. Gerber / DXF / SVG import

- **Import Graphics** takes DXF and SVG, with scale, layer and placement options, and "shapes on copper layers can make electrical connections" ([manual](https://docs.kicad.org/10.0/en/pcbnew/pcbnew.html#importing_vector_graphics)).
- **Create Tracks From Selection** makes tracks "that follow the source shape's outline" ([manual](https://docs.kicad.org/10.0/en/pcbnew/pcbnew.html#create-from-selection)). *Inference*: export vectorised traces as **centrelines with a width**, not filled outlines, or every trace becomes a loop around its own edge.
- **GerbView's Export to PCB Editor** is "a limited capability": flashes become vias, lines become tracks, and negative or rasterised items are lost ([GerbView manual](https://docs.kicad.org/10.0/en/gerbview/gerbview.html#file_menu)).
- The board importers (Altium, Allegro, PADS, Eagle and others) don't apply here.

### 3d. Scripting: can a script build the board?

**Yes.**
- **The SWIG `pcbnew` module:**
  - It runs "stand-alone, i.e. no instance of the PCB Editor is running" (`LoadBoard` … `board.Add()` … `Save()`).
  - It covers [`PCB_TRACK`](https://docs.kicad.org/doxygen-python-10.0/classpcbnew_1_1PCB__TRACK.html), [`PCB_VIA`](https://docs.kicad.org/doxygen-python-10.0/classpcbnew_1_1PCB__VIA.html) (`SetDrill`, `SetLayerPair`, `SetViaType`, `SetNet`), [`PCB_SHAPE`](https://docs.kicad.org/doxygen-python-10.0/classpcbnew_1_1PCB__SHAPE.html) for Edge.Cuts, [`NETINFO_ITEM`](https://docs.kicad.org/doxygen-python-10.0/classpcbnew_1_1NETINFO__ITEM.html), and `FootprintLoad` for library footprints ([manual: Scripting](https://docs.kicad.org/10.0/en/pcbnew/pcbnew.html#scripting)).
  - It is "deprecated as of KiCad 9.0", with removal planned for KiCad 11.0 ([dev docs](https://dev-docs.kicad.org/en/apis-and-binding/pcbnew/)). The kicad-python README says the bindings "still exist in KiCad 9 and 10, but are removed in KiCad 11" ([README](https://gitlab.com/kicad/code/kicad-python)).
- **The IPC API / `kicad-python`** (v0.9.3, 2026-12-01):
  - It has `begin_commit`, `create_items`, `update_items` and `push_commit` ([editor.py](https://gitlab.com/kicad/code/kicad-python/-/blob/main/kipy/editor.py)).
  - But "the IPC API in KiCad 9 and 10 only supports communication with a running instance of the KiCad GUI"; headless use via kicad-cli "was added for KiCad 11" ([add-on docs](https://dev-docs.kicad.org/en/apis-and-binding/ipc-api/for-addon-developers/)).
- *Inference, recommendation*: generate boards with the SWIG module (or raw s-expressions) on 10.x, and keep the extracted geometry in our own JSON, so moving to the IPC API later only means rewriting the writer.

### 3e. Netlist and schematic from a board

- **KiCad has no "schematic from PCB".** *Update Schematic from PCB* syncs designators, values, fields, footprints and net names into an *existing* schematic ([back annotation](https://docs.kicad.org/10.0/en/pcbnew/pcbnew.html#back-annotation)). A footprint without a symbol only gives "Cannot find symbol for footprint" ([backannotate.cpp](https://gitlab.com/kicad/code/kicad/-/blob/10.0.9/eeschema/tools/backannotate.cpp)).
- **A useful trick, from the same file:**
  - When a pin has no wire, back-annotation runs "Add label '%s' to %s pin %s net".
  - So: generate a schematic with one unwired symbol per footprint (matching designators and pin numbers), then back-annotate with "Re-link footprints ... based on their reference designators" and "Net names" ticked.
  - Every pin then gets its board net as a label. The result is electrically complete but unreadable *(inference: untested)*.
- **The board exports a netlist:** `kicad-cli pcb export ipcd356` writes IPC-D-356 ([CLI](https://docs.kicad.org/10.0/en/cli/cli.html#pcb_export_ipc_d_356)), and the PCB editor's Import Netlist "update[s] board connectivity".
- **Drawn schematics from a netlist:** [SKiDL](https://github.com/devbisme/skidl) (MIT, 3.0.0, 2026-10-16) produces "a placed-and-routed schematic ... as editable KiCad files" (KiCad 6-10). PCB ReTrace and cm68's tool (§4) do it too.

## 4. Free and open tools for PCB reverse engineering from images

| Tool | What it does | Output | Licence | Last activity | How far it gets |
|---|---|---|---|---|---|
| [PCB ReTrace](https://github.com/dev-lab/pcb-retrace) | Browser app: BOM on photos, manually stitched top/bottom overlay, click-to-trace nets with a checker, OpenCV stitching of close-ups, schematic generation | KiCad `.net`, `.kicad_sch`, SPICE | AGPL-3.0 or commercial | commit 2026-12-11 | Netlist and schematic from **manual** tracing |
| [PCB Tracer (cm68/traces)](https://github.com/cm68/traces) | Go/GTK: via detection, RANSAC side alignment on vias and gold fingers, DIP detection + Tesseract OCR, flood-fill auto-trace, union-find nets, "Seed KiCad Project" | `.kicad_pcb`, `.kicad_sch`, `.net` | GPL-3.0 | 2026-07-24 | 2-layer vintage boards; README lists 4+ layers and passive detection as missing |
| [pcb-reverse-engineering (ShadowsKeep)](https://github.com/ShadowsKeep/pcb-reverse-engineering) | Python / Claude Code plugin: to-scale map, CSVs of vias, pads and parts, copper map, KiCad board with underlays | `.kicad_pcb`, CSV | MIT | 2026-11-19 (new) | "Tested on one board: green solder mask, two layers"; netlist "experimental and unreliable"; about 0.5 mm |
| [PCBRE](https://github.com/pcbre/pcbre) | Qt/OpenGL "semiautomated and manual" tracing with layer alignment and stackup | own format; no export found | **no licence file** | 2022-12-09 | Manual multilayer tracing; stale |
| [svg2shenzhen](https://github.com/badgeek/svg2shenzhen) | Inkscape layers → KiCad | `.kicad_pcb` | GPL-3.0 | "discontinued" (README) | Artwork, not RE; points to [Gingerbread](https://github.com/wntrblm/Gingerbread) |
| PCB Tracer (pcbtracer.com) | Browser photo annotation, AI-assisted schematic | `.kicad_sch` (per comments) | not stated | [secondary] [Hackaday 2026-02](https://hackaday.com/2026/02/23/x-ray-a-pcb-virtually) | Not checked first-hand |
| [apertus pcb-prober](https://github.com/apertus-open-source-cinema/pcb-prober) | Flying-probe tester from 3D-printer parts, webcam fiducials, CSV test pads | measurements | GPL-2.0 | 2020-10 | Probing only |
| [AutoProber](https://github.com/GainSec/AutoProber) | GRBL 3018 CNC + microscope + oscilloscope; maps the target, probes approved pins | dashboard | PolyForm **Noncommercial** | one push, 2026-04 | Signal probing; ignores GRBL's probe pin for safety |
| [OpenBoardView](https://github.com/OpenBoardView/OpenBoardView) + [kicad-boardview](https://github.com/whitequark/kicad-boardview) | Viewer for repair "boardview" files; KiCad → boardview exporter | `.brd` | MIT; 0BSD | release 10.0.0 2026-05; 2025-02 | Lets our reconstruction be browsed like a repair boardview |

Notes:
- **Repair boardviews and leaked schematics** exist for many GPUs. They are proprietary, of unclear origin, and not linked here. Exporting our own reconstruction through kicad-boardview gives a clean equivalent *(inference)*.
- **Finished projects are traced by hand over images.** The C64 250407 replica began in SprintLayout in 2019, moved to KiCad, and adapted an existing schematic to the layout ([bwack/C64-250407-Replica-KiCad](https://github.com/bwack/C64-250407-Replica-KiCad), 2-layer). The CM5 (§1) was traced over KiCad reference images.

## 5. Academic work and datasets

| Work | Imaging | Resolution | What it automates |
|---|---|---|---|
| Kleber et al., [Automated PCB Reverse Engineering](https://www.usenix.org/conference/woot17/workshop-program/presentation/kleber) (WOOT 2017) | Canon 600D + 18-55 kit lens, whole board | 12 MP images, µm/px not given | Chip detection (">65 percent" found); OCR of 15/18 part numbers with Microsoft Cloud Vision, while "Tesseract failed to detect any"; datasheet mining. Connections left to "manual probing" |
| [PCB-DSLR](https://cvl.tuwien.ac.at/research/cvl-databases/pcb-dslr-dataset/) ([MVA 2015](https://www.mva-org.jp/Proceedings/2015USB/papers/10-38.pdf)) | Nikon D4, polarised light, 107 cm | "87.4 pixels per cm" ≈ 114 µm/px | 165 boards, IC boxes, some IC text |
| [FICS-PCB](https://eprint.iacr.org/2020/366) (2020) | DSLR + digital microscope; varied light, scale, sensor | not verified | 9,912 images of 31 boards, 77,347 component annotations |
| [FPIC](https://arxiv.org/abs/2202.08414) (JETC 2023) | Nikon D850, single unstitched shots | pixels/mm per image in a CSV | Component outlines, designators and text on 97 boards |
| [Botero et al.](https://arxiv.org/abs/2002.04210) (survey, JETC 2021) | Optical and X-ray | CT "10-50 µm for PCBs"; DSLR "85 µm" | Taxonomy; CT noise (solder artefacts, beam hardening, layer aliasing) |
| [Koblah et al.](https://par.nsf.gov/servlets/purl/10230900) (2021) | X-ray CT | 15 × 15 mm test board in 1357 px (≈11 µm); 280 × 210 mm Spartan-3 board in 1871 px (≈150 µm) *(arithmetic mine)* | Via detection: Hough-based IoU 0.69-0.89, their Mask R-CNN 0.63-0.73 |
| [EMLR-seg](https://arxiv.org/abs/2405.05745) (2024) | CT slices | not stated | Wires, vias and pads at 88.6 % mIoU |
| [Phoulady et al.](https://doi.org/10.1093/micmic/ozad067.979) (2023) | 2D X-ray | — | U-Net trained on synthetic data segments "nodes and connections", then graph traversal toward a netlist |

Takeaways *(inference)*:
- **Resolution is not our bottleneck.** Optical datasets are 3-30× coarser than our scans, so downsample to their scale to reuse their detectors, then refine at full resolution.
- **CT trades area for resolution.** A whole card at about 150 µm can't resolve 76-100 µm traces, so it would need about 100 fields of ~15 mm.
- **Not read:** the UF group's trace and layer-identification papers (PAINE 2020-21); the faculty site now returns 404.

## 6. The hard parts, concretely

### 6a. Inner layers

[Grand 2014](https://www.usenix.org/system/files/conference/woot14/woot14-grand.pdf), Table 1, compares the options:
- **2D X-ray** gives "composites of all PCB layers", rated "Poor".
- **CT** took 36 min plus 3 min of reconstruction for a field smaller than a 4-layer module; rated "Fair" success, "Excellent" quality, "$$$".
- **Delayering:**
  - Sandpaper: "Fair".
  - CNC milling: inner layers 2-5 of an iPhone 4 board (0.92" × 0.58") in about 2 h, in about 1 mil Z steps.
  - Surface grinding: each layer "clearly visible through the remaining fiberglass".

*Inference*: our machine has a spindle, 800 steps/mm and a Z-probe kit ([machine.md](../machine.md)), so milling is possible. It needs a probed Z map (the focus height map's 0.4 mm steps are far too coarse for dielectric layers of tens of µm) and dust extraction. Only on a dead card.

### 6b. Vias, blind and buried vias

- A via that matches one on the other side after registration is a through via. A via on one side only is blind, or a pad.
- Buried vias are invisible. The CM5 is a 2+6+2 build with microvias on 1-2, 2-3, 8-9 and 9-10, and buried vias 2-9 ([cm5-reveng](https://github.com/schlae/cm5-reveng)), which is why it had to be sanded.
- *Inference*: whether this card uses HDI is unknown; count one-sided vias first.

### 6c. Registering top and bottom

*Inference, standard practice:*
- Detect plated holes and finger pads on both mosaics, mirror the bottom, and fit a similarity transform with RANSAC. Report the residuals.
- Scale is the weak term, because stage positions alone were 2-4 mm off before overlap matching ([boardscan README](../../README.md)). The 83 mm finger span checks it.
- OpenPnP's fiducial maths applies ([prior-art note §1.4](prior-art.md)), and cm68's tool does the same RANSAC alignment on vias and fingers.

### 6d. BGA fan-out

*Inference:*
- Ball-to-via routing sits under the package and on inner layers.
- From the bottom side you see the via field under the GPU and memory, with the decoupling parts on it. Through-vias show where each ball escapes (assuming one via per ball), not where the net goes.
- GPU↔GDDR5 nets are mostly BGA to BGA on inner layers, so they are out of optical and probe reach.

### 6e. Traces under black solder mask

- Grand: "Darker colors make visual identification of traces difficult", and traces can "sometimes" be seen through mask, but removing it "will give a more clear view".
- *Inference*:
  - What we see is mostly the mask's relief over about 35 µm of copper, which is a lighting problem.
  - Test on one region:
    - the side lamp at four azimuths (turn the board 90° and re-scan the same grid);
    - grazing light;
    - cross-polarisation against glare ([quality note §2.7](image-quality.md)).
  - The height map can't see 35 µm of relief.
  - On a dead card, a fiberglass scratch brush is Grand's best-rated mask removal.

### 6f. From copper to netlist to schematic

*Inference:*
- **Steps:**
  1. Segment copper per layer.
  2. Label connected regions.
  3. Join them through through-vias and pads (union-find, as cm68's tool does).
  4. Give each pad its region's net.
  5. Write the nets into the board (`SetNet`), or as a netlist for Import Netlist.
- **Limits:** anything continuing on an inner layer ends at a via, so expect fragments that need merging by probing or by judgement.
- **Schematic:** start from §3e's labelled-pin draft, then draw readable sub-circuits (VRM phases, fan control, display outputs, straps) by hand.

## 7. What we could realistically do, ordered by payoff vs effort

All estimates are *inference*.

**(a) KiCad "placement board": high payoff, about 1-2 weeks of evenings.**
1. **Outline:** the background mask `background.py` already computes, simplified to Edge.Cuts.
2. **Holes:** Hough circles on plated rings.
3. **Edge:** place `Connector_PCBEdge:BUS_PCIexpress_x16` by fitting its pads to the fingers.
4. **Parts:**
   - Detect bodies at about 20 µm/px (thresholds, or a detector fine-tuned on FPIC/FICS-PCB), then measure them at full resolution.
   - Pick footprints by body size, e.g. `C_0402_1005Metric`.
   - Use the BGA [footprint wizard](https://docs.kicad.org/10.0/en/pcbnew/pcbnew.html#footprint-wizards) for the memory and GPU, since `Package_BGA` has no GDDR-named footprint.
   - Use the height map to separate parts from the board and to query the CERN DB for tall parts.
5. **Designators:** OCR with [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (v3.8.0), [docTR](https://github.com/mindee/doctr) (v1.2.0) or [Tesseract](https://github.com/tesseract-ocr/tesseract) (5.5.5), all Apache-2.0. At 150-200 px per character that is easy. Pairing designators with parts on dense areas is the real work.
6. **Write the board:** the SWIG script plus both scans as reference images.
7. **Accuracy and output:** about 0.05 mm locally; global scale only as good as the finger check. Export a boardview for OpenBoardView.

**(b) Outer-layer copper and vias: medium payoff, 2-4 weeks, uncertain.**
- After the lighting test (§6e): segment copper, skeletonise to centrelines plus widths, and write tracks, vias and plane zones.
- PCB ReTrace or cm68's tool serve as a manual fallback.
- Good on open areas and planes; nothing under parts.

**(c) Register both sides: high payoff, about 1 day.** See §6c. Everything else builds on it.

**(d) Extra hardware.**

*Continuity probe on the CNC:* the best value for connectivity, 1-3 weeks.
- **Probe:** a spring-loaded pogo pin beside the lens, with a calibrated offset and the stylus finger's compliance.
- **Touch detection:** GRBL reports a triggered probe pin as `Pn:P` in `?` status ([interface.md](https://github.com/gnea/grbl/blob/master/doc/markdown/interface.md)). Stock GRBL pulls that pin up internally ([settings.md, `$6`](https://github.com/gnea/grbl/blob/master/doc/markdown/settings.md)), but our vendor board runs `$6=1` with an unknown circuit. Measure its voltage and current before touching a board, and use a current-limited ohmmeter for the measurement itself.
- **Fixed leads:** one moving probe can't test pad against pad, only pad against fixed leads.
  - A PCIe x16 socket wired to an analogue multiplexer gives 164 references per touch.
  - Add clips on the power rails and display connectors.
  - That maps interface and rail nets through inner layers and under BGAs, for every exposed pad.
- **Limits:**
  - Tented vias and BGA balls can't be touched.
  - 0402 pads need about 0.1 mm accuracy, so use camera-guided final positioning.
- **Output:** IPC-D-356 or a KiCad netlist, imported into the board.

*CT:* only through a service, in about 100 small fields; cost not researched.

*Delayering:* §6a, only on a sacrificial card.

**(e) Out of reach for this card**, short of destroying it or paying for extensive CT:
- inner-layer geometry and buried vias;
- BGA-to-BGA nets;
- values of unmarked MLCCs;
- stackup and impedance;
- a fabricable copy. The CM5 author, after sanding all ten layers, still calls his not fabricable.

## Open questions / not verified

- **FICS-PCB imaging resolution:** the IACR PDF sat behind a bot check and was not read.
- **UF group CT papers** (Asadizanjani et al. 2015/2017) and the PAINE trace work: the faculty site returns 404, so their CT settings are not quoted.
- **Read from source but untested:** the back-annotation label trick, 6350 PPI scaling, and reference-image performance at 20 µm/px.
- **`kicad-python` versions:** whether `place_footprint_from_library` and `import_netlist` (development docs) exist in the release for KiCad 10.0.x.
- **The card itself:** whether it has blind or buried vias, and whether its vias are tented. Check on the scans.
- **The vendor GRBL board's probe input:** its electrical details.
- **Hackaday-only sources:** PCB Tracer (pcbtracer.com) and LACED (laser and chemical delayering, [secondary] [Hackaday](https://hackaday.com/2025/05/15/laced-peeling-back-pcb-layers-with-chemical-etching-and-a-laser)) were not checked first-hand.
