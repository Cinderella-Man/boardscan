# Boardscan image quality: measuring it, cleaning dust, sharpening, seamless mosaics

Date researched: 2026-12-14

Source labels: unlabelled links are primary (papers, official docs, source code, a tool author's own blog). **[secondary]** = practitioner write-ups, vendor or retailer pages. **[community]** = forums and Q&A. *Inference* marks my own reasoning or arithmetic, not something a source states.

Setup assumed: Canon 200D (3.72 µm pixels), EF-S 18-55 at 55 mm on tubes, m ≈ 0.93 (≈ 4.0 µm of board per pixel), f/8, JPEG "Fine Detail", fixed 5600 K side lamp, 10-slice focus stacks 0.4 mm apart, 224 tiles at 50% overlap, about 1.5 GP mosaic.

**Numbers worth knowing** *(inference, from formulas in [Imatest: diffraction](https://www.imatest.com/docs/diffraction-and-optimum-aperture/) and the N·(m+1) term in [Zerene's macro DOF table](https://zerenesystems.com/cms/stacker/docs/tables/macromicrodof); λ = 0.55 µm)*:

| | f/8 now (N_eff ≈ 15.4) | f/5.6 (N_eff ≈ 10.8) |
|---|---|---|
| Airy disc diameter, 2.44·λ·N_eff | 20.7 µm = 5.6 px | 14.6 µm = 3.9 px |
| Diffraction cutoff, 1/(λ·N_eff) | 0.44 cycles/px (Nyquist is 0.5) | 0.63 cycles/px (beyond Nyquist) |
| Diffraction MTF at 0.2 / 0.3 / 0.4 cycles/px | 0.44 / 0.20 / 0.03 | 0.60 / 0.41 / 0.25 |
| Diffraction-only MTF50 | 0.18 cycles/px (a 23 µm period on the board) | 0.25 cycles/px (16 µm) |
| Zerene max focus step at 1x (DOF) | 0.56 mm (we use 0.4 = 0.7x) | 0.28 mm (use about 0.2) |

These are upper bounds: lens aberrations, the anti-aliasing filter and demosaicing only lower them.

## Top recommendations (ordered by expected payoff for this setup)

1. **Fix the illumination before fixing images.** The darker centre and the row-to-row steps come from a flat field that changes from tile to tile, because the lamp is fixed while the lens (and its shadow) moves. Choose one: (a) mount diffuse light on the moving head (ring, dome or two diffused LEDs), so every frame sees the same light; or (b) keep the lamp and record a **per-position flat scan**: one frame per grid position of a matte white or grey target at board height, slightly defocused. Then divide each tile by its own flat in linear space. See §1b and §4.
2. **Shoot RAW and process in linear 16-bit.** Turn off in-camera sharpening, Auto Lighting Optimizer and lens corrections, and fix the white balance. Flat-fielding, gain matching, blending, deconvolution and slanted-edge MTF all assume linear, unsharpened data. See §5.
3. **Remove residual per-tile gain from the overlaps** (Brown-Lowe least squares on low-res overlap means, per channel) before stitching. Once 1 and 3 are done, even hard nearest-tile seams should disappear, with no multi-band blending needed. See §4.
4. **Build a razor-blade measurement harness on the CNC.** Measure MTF50 and MTF50P at several frame positions and through focus (MTF Mapper `--single-roi` on linear crops). Also leave a blade in one corner of every scan as a built-in resolution reference. See §1a.
5. **A/B test f/5.6 with 0.2 mm steps against f/8 with 0.4 mm steps.** The diffraction cutoff rises from 0.44 to 0.63 cycles/px. This is the only change that adds real detail; deconvolution can't recover what diffraction has removed. Let the harness decide, because aberrations at f/5.6 may eat the gain at the edge of the field used.
6. **Correct lateral chromatic aberration (CA) before stacking**, then try **stacking each colour channel separately** to fight the axial-CA fringes on defocused edges. See §1c.
7. **Dust: prevent first, then detect conservatively.** Detect only inside solder-mask regions (top-hat for specks, Frangi for fibres), protect copper, silkscreen and vias, and inpaint small masks with Telea or biharmonic inpainting. Never use generative inpainting on a documentation scan. Use scans taken before and after blowing the board clean as ground truth. A dark-field (grazing-light) frame makes the best dust detector. See §2.
8. **Deconvolve only after steps 1-6**: Richardson-Lucy with 10-30 iterations and a measured, position-dependent PSF, applied to linear stacked tiles before stitching. Expect real gains only up to about 0.3 cycles/px at f/15. See §3.
9. **Colour: photograph a ColorChecker Classic Nano once per lighting setup.** Fit a 3x3 matrix or an ArgyllCMS matrix profile, report mean and max ΔE2000, and keep a small neutral patch in every scan for white balance. See §1c.
10. **Score every pipeline change with a fixed set of numbers**: blade MTF50P (centre and edge of the used region), overlap FRC resolution, seam step %, BaSiC's overlap score Γ′, two-frame noise σ and ΔE2000. Compute them on identical, registered crops. Don't base decisions on BRISQUE or NIQE scores. See §1.

## 1. Measuring image quality

### 1a. Sharpness and resolution

**Ranked methods:**

1. **Slanted edge (ISO 12233) on a razor blade.** It gives absolute numbers that can be compared across lenses and settings.
   - ISO 12233:2014/2017 specifies low-contrast **4:1** edges, because the older >40:1 charts clipped ([Imatest: eSFR ISO](https://www.imatest.com/imaging/iso-12233/)). The edges are slanted about **5°** ([MathWorks: eSFR chart](https://www.mathworks.com/help/images/anatomy-of-an-esfr-chart.html)).
   - **MTF Mapper** (free, Linux): `mtf_mapper --single-roi -q crop.png outdir` analyses one edge per crop. The crop needs at least 30 px on each side of the edge (only pixels within 28 px are used), and the MTF50 value is in column 4 of `edge_mtf_values.txt`. `--bayer red|green|blue` works on undemosaiced crops that start with an RGGB pattern ([MTF Mapper: single-ROI mode](https://mtfmapper.blogspot.com/2017/05/new-single-roi-input-mode.html)). A [user guide](https://sourceforge.net/projects/mtfmapper/files/mtf_mapper_user_guide.pdf/download) is also available.
   - **Linearity matters.** The slanted-edge method assumes linear intensities. JPEGs without an ICC profile or Exif data are assumed to be sRGB, and the author recommends raw files, for example `dcraw -4 -T` ([MTF Mapper: device profiles](https://mtfmapper.blogspot.com/2018/02/device-profile-support.html)).
   - **Choose the summary number carefully.** MTF50 keeps rising with sharpening "even if the sharpening halo badly damages image quality". MTF50P (the frequency where MTF falls to half its *peak*) is less fooled ([Imatest: sharpness](https://imatest.com/docs/sharpness)). With in-camera sharpening on, report MTF50P, or better, shoot raw.
2. **Overlap FRC (Fourier ring correlation): no target needed, measured on every scan.** Every board point appears in two or more independent exposures, thanks to the 50% overlap. FRC correlates two images of the same area ring by ring in Fourier space; the resolution is where the curve drops below **1/7 ≈ 0.143** ([Nieuwenhuizen et al. 2013](https://www.nature.com/articles/nmeth.2448), [PMC copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC4149789)).
   - Pitfalls *(inference)*: register the two crops with subpixel accuracy (`skimage.registration.phase_cross_correlation`) and remove the residual shift with a Fourier phase ramp rather than interpolation. Apply a Hann window. The two tiles see the area through different parts of the lens, so the result is a combined figure. Sharpening and aliasing correlate between exposures and push the curve up.
   - A single-image alternative is decorrelation analysis, which has no parameters and comes as an ImageJ plugin ([Descloux et al. 2019](https://www.nature.com/articles/s41592-019-0515-7)).
3. **Natural edges in the scan** (straight pad or trace edges at 2-10° to the pixel grid, run through `--single-roi`). Good for *relative* comparisons only. *Inference*: etched copper has sloped sidewalls tens of µm wide, comparable to the blur itself, so absolute MTF comes out low.
4. **Local sharpness maps** (Tenengrad = mean of Sobel gx²+gy², variance of Laplacian, or energy in a high-frequency band of the FFT, computed per 256 px block).
   - These scores depend on content, noise, contrast and window size. [Pertuz et al. 2013](https://doi.org/10.1016/j.patcog.2012.11.011) evaluate focus measures under exactly these factors.
   - *Inference*: use them only as **ratios on the same registered board patch**, for example the patch seen near the centre of tile A versus near the edge of tile B. That cancels content and gives a field-falloff map of the lens for free.
   - [`skimage.measure.blur_effect(img, h_size=11)`](https://scikit-image.org/docs/stable/api/skimage.measure.html) returns 0 (sharp) to 1 (blurred), based on Crete et al. 2007. Keep `h_size` fixed between runs.
5. **No-reference IQA (BRISQUE, NIQE): avoid for decisions.**
   - OpenCV's BRISQUE model was trained on the LIVE-R2 database of natural photos ([OpenCV docs](https://docs.opencv.org/4.x/d8/d99/classcv_1_1quality_1_1QualityBRISQUE.html)). NIQE learns from pristine natural images ([Mittal et al.](https://typeset.io/papers/making-a-completely-blind-image-quality-analyzer-4rsald8tn3)).
   - *Inference*: PCB macro images are far outside that distribution, and noise and halos shift the statistics these metrics use.
   - `cv2.quality` is probably missing from Ubuntu's python3-opencv, because Debian's contrib build doesn't list the `quality` module ([Debian package](https://packages.debian.org/sid/libopencv-contrib410)). If you want the scores anyway, [pyiqa](https://github.com/chaofengc/IQA-PyTorch) has them.

**DIY razor-blade target at 1:1:**
- Use a new stainless blade, flat at board height. Blacken it and tape over the perforations to avoid false edges, as one practitioner does ([secondary] [Kasson: MTF testing](https://blog.kasson.com/the-last-word/mtf-testing-lighting)).
- Light it from behind through a diffuser, or place it over a uniform light-grey background far enough below to be fully out of focus. At 5x one forum practitioner puts the background "an inch or two behind" the blade. Keep the background from clipping, **crop without resizing**, and sanity-check results against the diffraction cutoff ([community] [photomacrography.net thread](https://www.photomacrography.net/forum/viewtopic.php?p=226321)).
- At our cutoff of 0.44 cycles/px, any MTF above that is an artefact *(inference)*. Defocus blur on the sensor is about Δz·m²/N_eff, so a background 7 mm below is blurred by about 100 px *(inference)*.
- **Let the CNC do the work** *(inference)*:
  - step the blade to a 5×3 grid of frame positions, and at each one do a Z sweep in 0.05 mm steps;
  - rotate the blade 90° for sagittal versus tangential edges.

  This separates field curvature (the best-focus Z changes across the frame, which stacking already compensates) from true aberrations (the peak MTF itself drops). It also tells you how sharp the frame is at the edge of the **used region**: with 50% overlap and nearest-tile assignment, only about the central 50%×50% of each frame reaches the mosaic.

### 1b. Brightness uniformity, flat field, seam visibility

- **What microscopy does:**
  - **BaSiC** models each image as flat-field S(x) × true image + dark-field D(x), plus a per-image baseline. It estimates S and D from the tiles themselves.
  - It improves image quality "with as few as five images" (WSIs typically have 50-200 tiles), and corrected whole-slide images show "no discontinuities" at stitching.
  - Its quality score Γ′ is the difference between overlapping corrected image pairs, normalised by the uncorrected difference; <1 means less shading ([Peng et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5472168/)).
  - Python: `pip install basicpy`; `BaSiC(get_darkfield=False, working_size=128).fit(stack)`, then `.transform(...)` and the `.flatfield` attribute ([API](https://basicpy.readthedocs.io/en/latest/api.html), [repo](https://github.com/peng-lab/BaSiCPy)).
- **What panorama tools do:**
  - Hugin's `vig_optimize` fits vignetting, the EMoR camera response curve, exposure and white-balance multipliers from overlaps. The vignetting fit needs "partial overlap, ideally around 50%", which is our layout ([Hugin manual](https://hugin.sourceforge.io/docs/manual/Vig_optimize.html)).
  - `fulla --flatfield=img` divides by flatfield/mean(flatfield) ([fulla man page](https://dyn.manpages.debian.org/trixie/hugin-tools/fulla.1.en.html)).
  - Brown-Lowe gain compensation and block-based gains are covered in §4.
- **Pitfall for this rig** *(inference)*: BaSiC and vig_optimize assume **one** flat field shared by all frames. A fixed side lamp breaks that, because the lens shadow and the falloff from the lamp differ per position. Hence the per-position flat scan or a light that moves with the camera. A flat scan corrects the lamp's large-scale gradient across the board too, which no overlap method can see.
- **Metrics to log** *(inference, except where cited)*:
  1. Flat-field residual: the coefficient of variation (std/mean) of the heavily blurred mean of all corrected tiles. It should approach 0 as the correction improves (BaSiC's idea).
  2. Per overlap pair: the residual gain ratio, median(tile i)/median(tile j) over the overlap, per channel, in linear data. Plot it against row, column and **capture time** to tell flat-field error (a pattern across rows and columns) from lamp drift (a trend over time). Aim for under 1%.
  3. BaSiC's Γ′ score, as above.
  4. Seam step profile: average many strips across seam lines and report the step as a percentage of the local mean.
  5. A gradient-domain seam cost: the seam should introduce no edge that exists in neither source ([Levin et al. 2004](https://webee.technion.ac.il/people/anat.levin/papers/blending.html)).

### 1c. Colour: white balance, accuracy, chromatic aberration

- **With a chart:**
  - The Calibrite ColorChecker Classic Nano is 24×40 mm ([secondary] [retailer spec](https://www.adorama.com/cbcnano.html)), so it is a 3-4 frame mini-mosaic at our scale. Sample the patch centres yourself: the machine-learning detector in `colour-checker-detection` is trained only on the full-size Classic 24 and "will not work with ColorChecker Nano" ([PyPI](https://pypi.org/project/colour-checker-detection)).
  - Fit a 3x3 matrix in linear RGB, or build an ICC profile with ArgyllCMS `scanin` + `colprof -am` (matrix) ([colprof](https://argyllcms.com/doc/colprof.html); [secondary] [workflow](https://ninedegreesbelow.com/photography/well-behaved-camera-profile.html)).
  - Report ΔE2000: [`colour.delta_E`](https://colour.readthedocs.io/en/latest/generated/colour.delta_E.html) defaults to CIE 2000, and [`skimage.color.deltaE_ciede2000(lab1, lab2)`](https://scikit-image.org/docs/stable/api/skimage.color.html) does the same.
- **Without a chart:**
  - Specular highlights on dielectrics take roughly the illuminant's colour (the dichromatic model, used for illuminant estimation by [Tominaga & Wandell 1989](https://web.stanford.edu/~wandell/data/papers/TominagaWandell1989.pdf)). So glints on glossy solder mask estimate the white balance.
  - *Inference*: metals tint their highlights (copper and gold), so don't use pads. The most reliable option is a small grey-card or PTFE patch at the board edge in every scan. Report the white-balance error as the a*/b* (or rg-chromaticity) offset of that patch.
- **Lateral (transverse) CA**, the red/blue offset that grows towards the corners:
  - **Measure it**: `mtf_mapper --ca` reports the red and blue shifts relative to green in px. Its target accuracy is 0.1 px at SNR ≥ 30, raw is preferred, and radial edges are skipped unless you use `--single-roi` ([MTF Mapper: CA](https://mtfmapper.blogspot.com/2020/07/lateral-chromatic-aberration.html)). Imatest normalises the result as CA% = CA px / distance from the centre ([Imatest](https://imatest.com/docs/sfr_chromatic)).
  - **Correct it**:
    - Hugin `tca_correct` estimates fulla parameters from photos with "a lot of contrast over the entire image area" ([man page](https://dyn.manpages.debian.org/trixie/hugin-tools/tca_correct.1.en.html)).
    - RawTherapee's raw-level auto CA correction runs up to 5 iterations ([RawPedia](https://rawpedia.pixls.us/chromatic_aberration/)); darktable has a "raw chromatic aberrations" module ([manual](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/raw-chromatic-aberrations/)).
    - rawpy's `chromatic_aberration=(red_scale, blue_scale)` scales the channels radially ([rawpy Params](https://letmaik.github.io/rawpy/api/rawpy.Params.html)).
    - Lens profiles assume normal focus distances; on tubes, measure your own *(inference)*.
- **Axial (longitudinal) CA** causes our fringes on slightly defocused edges: R, G and B focus at different depths, and no geometric warp fixes it ([secondary] [PetaPixel](https://petapixel.com/2026/06/14/what-is-longitudinal-chromatic-aberration-and-why-is-it-so-hard-to-correct/)).
  - *Inference*: a focus stack picks the slice where *luminance* is sharpest, which leaves R and B slightly off-focus at height steps.
  - Try **stacking each channel separately**: split R, G and B into three grey stacks, run enfuse or focus-stack on each with the same alignment, then merge. Compare fringe chroma at component edges.
  - Fallback: a defringe filter (desaturate purple/green pixels next to strong edges).

### 1d. Noise and compression artefacts

- **Temporal noise:** take two frames at the same position; σ = std(A−B)/√2, the two-image method EMVA 1288 calculations use ([Imatest: uniformity statistics](https://www.imatest.com/support/docs/22-2/uniformity-statistics/)).
- **In one image:** `skimage.restoration.estimate_sigma(img, channel_axis=-1)` gives a wavelet MAD estimate that assumes Gaussian noise ([docs](https://scikit-image.org/docs/stable/api/skimage.restoration.html)). Run it on flat solder-mask patches.
- **Measure after stacking too:** focus stacking "has a tendency to increase noise", which is why focus-stack has a `--denoise` option ([man page](https://manpages.opensuse.org/Tumbleweed/focus-stack/focus-stack.1.en.html)).
- **JPEG:**
  - Read the quantisation tables with Pillow's `Image.open(f).quantization` ([Pillow](https://pillow.readthedocs.io/en/stable/reference/JpegPresets.html)) to confirm the quality setting.
  - Blockiness, as gradient energy at 8-px block boundaries versus inside blocks, is the classic no-reference JPEG feature ([Wang, Sheikh & Bovik 2002](https://ece.uwaterloo.ca/~z70wang/publications/icip02.pdf)).
  - *Inference*: the real damage comes later in the pipeline. A flat-field division multiplies 8-bit quantisation steps and in-camera halos by the centre-to-corner gain, and deconvolution amplifies them again. RAW avoids both.

## 2. Removing dust, lint and grit without removing features

**Ranked approach:**

1. **Prevent it** *(practice)*: blow the board with an air blower, use an anti-static brush, and use a tacky roller on bare boards. Cleaning is the only "removal" that can't fabricate anything.
2. **Tell sensor dust from board dust.** Sensor dust sits at the same pixel in every tile and gets sharper at small apertures ([community] [explanation](https://www.uniquephoto.com/community/qa/why-does-stopping-down-make-sensor-dust-more-visible-in-test-shots)), and we work at f/15 effective.
   - *Inference*: the median of high-pass-filtered tiles across the whole scan reveals it.
   - A per-position flat scan taken with the same sensor dust divides most of it out.
3. **Detect, classically, only where it's safe** (on the solder mask). *Inference, built on the cited operators:*
   - **Region:** build a solder-mask mask (dark, uniform, a large connected area, eroded by 5-10 px). Build a **protected mask** too: copper, tin and gold (bright or saturated), white silkscreen, and circles from `cv2.HoughCircles` for vias, all dilated by about 10 px. Never touch pixels outside mask-minus-protected.
   - **Specks:** a white top-hat keeps objects "smaller than the structuring element and brighter than their surroundings" ([skimage example](https://scikit-image.org/docs/0.26.x/auto_examples/filters/plot_tophat.html)). Use `morphology.white_tophat(L, morphology.disk(r))` with r just above the largest speck (about 10-25 px = 40-100 µm), then threshold against the local noise σ.
   - **Fibres:** Hessian ridge filters detect "ridge structures where the intensity changes perpendicular but not along the structure" ([skimage ridge filters](https://scikit-image.org/docs/0.26.x/auto_examples/edges/plot_ridge_filter.html)). Use `filters.frangi(L, sigmas=range(1, 5), black_ridges=False)` for bright lint on dark mask, and keep long, thin connected components.
   - **Grit** (3D) shows a lit side plus a shadow under the side lamp: look for paired bright and dark blobs.
   - **Object filters** (`skimage.measure.regionprops`): area, eccentricity, solidity, colour. Silkscreen dots are round, uniformly white and sharp-edged; lint is often grey or coloured with irregular edges.
4. **Learned detection** if the rules stall:
   - scikit-image's trainable segmentation combines `feature.multiscale_basic_features` with `future.fit_segmenter` and a RandomForest; the gallery example uses `n_estimators=50, max_depth=10, max_samples=0.05` ([example](https://scikit-image.org/docs/0.26.x/auto_examples/segmentation/plot_trainable_segmentation.html)). Train on a few labelled crops (dust / mask / feature).
   - Related prior art: PCB inspection treats dust as a "pseudo defect" behind false calls ([arXiv 1310.6654](https://arxiv.org/pdf/1310.6654)). WSI quality control flags artefacts with image metrics plus classifiers ([HistoQC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6552675)). Old-photo restoration detects scratches with a trained network and treats them as inpainting ([Wan et al. 2020](https://arxiv.org/abs/2004.09484)).
5. **Inpaint small masks only.** Dilate each detection by 2-3 px first.
   - `cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)` (fast marching, [Telea 2004](https://webspace.science.uu.nl/~telea001/uploads/PAPERS/JGT04/paper.pdf)) or `INPAINT_NS` ([Bertalmio et al. 2001](https://www.math.ucla.edu/~bertozzi/papers/cvpr01.pdf)). Non-zero mask pixels are filled ([OpenCV tutorial](https://docs.opencv.org/4.x/df/d3d/tutorial_py_inpainting.html)).
   - `skimage.restoration.inpaint_biharmonic(img, mask, channel_axis=-1, split_into_regions=True)`; region splitting lowers memory use ([docs](https://scikit-image.org/docs/stable/api/skimage.restoration.html)).
   - `cv2.xphoto.inpaint(src, mask, dst, cv2.xphoto.INPAINT_FSR_BEST)`. **Its mask polarity is inverted** (non-zero = valid) ([header docs](https://docs.opencv.org/4.x/d7/d72/xphoto_2include_2opencv2_2xphoto_2inpainting_8hpp.html)).
   - Patch-based ([PatchMatch](https://gfx.cs.princeton.edu/pubs/Barnes_2009_PAR/index.php)) and deep ([LaMa](https://arxiv.org/abs/2109.07161)) inpainting synthesise plausible texture. *Inference*: on a PCB "plausible" can mean an invented trace or via, so keep them out of documentation scans.
   - The classic "Dust & Scratches" filter is a median gated by a threshold ([Adobe](https://helpx.adobe.com/au/photoshop-elements/using/noise-filters.html)). Inside a mask region, a gated median is often enough on plain solder mask.
6. **Validate that nothing real was removed** *(inference)*:
   - **Ground truth from the machine:** scan, blow or brush the board, then rescan the same grid; the CNC repeats positions. Register the two scans; what changed is loose dust. That gives free labels for recall.
   - **Hand-label 30-50 crops** with protected features: vias, joints, 0201 parts, silkscreen dots, test points. Report object-level precision and recall for dust, and a **protected-pixel damage rate** (the fraction of protected pixels changed by more than ΔE 2). The damage rate must be 0.
   - Keep a viewer layer showing |cleaned − original|, and review the largest 50 edits by hand.
7. **Lighting tricks:**
   - **Dark field** is the strongest. Light at a very low angle from close by ("0.5 to 2 cm") makes dust and lint stand out on a dark flat surface ([secondary] [Vision-Doctor](https://www.vision-doctor.com/en/lighting/ien-t2/dark-field-illumination.html)). *Inference*: a ring of low-angle LEDs on the head, one extra single frame per position (no stack), gives a dust mask to apply to the bright-field mosaic.
   - **Two lighting directions:** shadows move with the light while flat printing doesn't; that is the principle behind multi-light imaging such as RTI ([Historic England](https://live.historicengland.org.uk/images-books/publications/multi-light-imaging-heritage-applications/heag069-multi-light-imaging)).
   - **Polarisation:** specular reflection is usually polarised and diffuse reflection treated as unpolarised ([Nayar et al. 1997](https://www.doi.org/10.1023/A:1007937815113)). So cross-polarisers remove glare from the glossy mask and from metal, while dust stays bright. But diffuse white silkscreen also stays bright, so polarisation helps against glare, not against silkscreen *(inference)*. OpenPnP users found polarisers removed glare but made PCB fiducials hard to see ([community] [thread](https://groups.google.com/g/openpnp/c/7yUivDAALIg)); diffuse lighting is the usual first fix ([community] [CircuitNet](https://www.circuitnet.com/experts/87097.html)).

## 3. Sharpening and deconvolution at f/15 effective

- **What can be recovered:** the diffraction MTF at f/15.4 is 0.44, 0.20 and 0.03 at 0.2, 0.3 and 0.4 cycles/px, with a hard cutoff at 0.44 (table above). Sharpening "can't restore detail where MTF is very low (under about 10%)" ([Imatest: sharpness](https://imatest.com/docs/sharpness)). *Inference*: deconvolution can restore contrast up to about 0.3-0.35 cycles/px and nothing beyond, and opening up to f/5.6 is the physical fix.
- **Ranked methods:**
  1. **Richardson-Lucy with a measured PSF.**
     - Call `skimage.restoration.richardson_lucy(img, psf, num_iter=50, clip=True, filter_epsilon=None)`. `num_iter` "plays the role of regularisation", so use 10-30. With `clip=True` the output is clipped to [-1, 1], so pass linear float data in [0, 1]. `filter_epsilon` avoids dividing by tiny numbers ([docs](https://scikit-image.org/docs/stable/api/skimage.restoration.html)).
     - RL amplifies noise without regularisation. RL with total-variation regularisation suppresses oscillations while preserving edges ([Dey et al. 2006](https://hal.archives-ouvertes.fr/inria-00070726)).
     - *Inference*: pad with `np.pad(mode='reflect')` to avoid ringing at tile borders, and stop iterating when the blade MTF starts growing bumps.
  2. **Wiener:** `restoration.wiener(img, psf, balance)` runs in one pass, and `restoration.unsupervised_wiener` estimates its hyperparameters with a Gibbs sampler ([docs](https://scikit-image.org/docs/stable/api/skimage.restoration.html)). It is fast and good for A/B tests, but rings more at strong edges *(inference)*.
  3. **RawTherapee Capture Sharpening** (no code to write):
     - RL deconvolution with a Gaussian PSF, applied "to the raw file immediately after demosaicing", in linear gamma.
     - Auto radius, plus a **corner radius boost** for soft corners, a contrast-threshold mask that avoids sharpening noise, and auto-limited iterations.
     - For focus stacking it suggests a lower manual radius ([RawPedia](https://rawpedia.pixls.us/capture_sharpening/)). One user notes corner softness is often directional, which a radial boost can't model ([community] [thread](https://discuss.pixls.us/t/new-tool-capture-sharpening/14197)).
  4. **Blind deconvolution:** not needed. With a CNC and a razor blade, measuring the PSF is easier and more trustworthy.
- **Theoretical vs measured PSF:**
  - An Airy PSF integrated over each pixel is only a lower bound. The real PSF also includes residual defocus (from the stack step), field-dependent aberrations, the anti-aliasing filter and demosaicing. Canon's own diffraction correction also targets the low-pass filter ([Canon EOS 850D manual](https://cam.start.canon/en/C002/manual/html/UG-06_Shooting-1_0090.html); the 200D menu may differ).
  - Measure instead: take the blade's edge profile, differentiate to the line spread, take the MTF, and fit a radial model (a Gaussian, or Airy convolved with a Gaussian). One practitioner fitted a PSF model to a slanted-edge MTF for RL deconvolution. He warns it is valid only near the centre and that one compromise PSF "may end up doing more damage than good" ([secondary] [Strolls with my Dog](https://www.strollswithmydog.com/estimate-lens-psf)).
- **Spatially varying PSF:** lens blur is "not only spatially-varying, but also asymmetric", and spatially varying models give more uniformly sharp results than invariant deblurring ([Kee et al. 2011](https://research.adobe.com/publication/modeling-and-removing-spatially-varying-optical-blur/)). *Inference*: measure PSFs on a 3×3 grid covering the used central region of the frame. Deconvolve overlapping zones and cross-fade them with smooth weights. Do this **per tile, after stacking and before stitching**, because the stitched mosaic no longer knows each pixel's frame position.
- **Pitfalls:**
  - Never deconvolve JPEGs that are already sharpened.
  - Keep `clip` consistent with the data range.
  - Check noise σ before and after.
  - A system MTF above the diffraction curve at *medium* frequencies is normal after sharpening ([Imatest](https://www.imatest.com/docs/diffraction-and-optimum-aperture/)); MTF above the cutoff is an artefact.
  - Strong sharpening with radius above 3 creates bumps that distort MTF50 ([Imatest: sharpening](https://www.imatest.com/docs/sharpening)).

```python
import numpy as np
from scipy.special import j1
def airy_psf(n_eff=15.4, pix_um=3.72, lam_um=(0.46, 0.53, 0.60), w=(0.25, 0.5, 0.25), size=21, os=8):
    """Polychromatic Airy intensity PSF, integrated over each pixel (lower bound on the real PSF)."""
    c = (np.arange(size * os) - (size * os - 1) / 2) / os * pix_um
    r = np.hypot(*np.meshgrid(c, c))
    psf = np.zeros_like(r)
    for lam, wt in zip(lam_um, w):
        x = np.maximum(np.pi * r / (lam * n_eff), 1e-9)   # first zero at r = 1.22*lam*N
        psf += wt * (2 * j1(x) / x) ** 2
    psf = psf.reshape(size, os, size, os).sum(axis=(1, 3))
    return psf / psf.sum()
```

## 4. Seamless mosaics at gigapixel scale

**Ranked fixes for the residual brightness steps:**

1. **Flat-field each tile**, using a light that moves with the camera or a per-position flat scan (Top recommendation 1). *Inference*: a step between *rows* means the top and bottom halves of the frame differ, which is a frame-fixed vertical gradient from the side lamp. That is a flat-field problem, not a blending problem.
2. **Per-tile gain from overlaps** (per channel, linear data):
   - Brown & Lowe minimise Σ N_ij[(g_i·Ī_ij − g_j·Ī_ji)²/σ_N² + (1−g_i)²/σ_g²], using the mean of each image over each overlap, with σ_N = 10 (on a 0-255 scale) and σ_g = 0.1, solved in closed form ([Brown & Lowe 2007](https://www.cs.ubc.ca/~lowe/papers/07brown.pdf)).
   - Block-based variants correct brightness per block and then smooth the result ([Uyttendaele et al. 2001](https://www.microsoft.com/en-us/research/?p=155105)).
   - *Inference*: with a fixed lamp, allow each tile a gain plus a linear gradient fitted from the four overlap strips. Use medians that exclude saturated and specular pixels, because glare changes with viewpoint, and no gain can fix glare. Compute the overlap statistics on 1/8-scale tiles; the gains are low-frequency.
3. **OpenCV `cv2.detail`** (good for prototypes):
   - `GainCompensator` solves the same system, with α = 0.01 and β = 100 hard-coded.
   - `BlocksGainCompensator(bl_width=32, bl_height=32)` solves one gain per block. It smooths the gain maps with a [0.25, 0.5, 0.25] kernel, 2 iterations by default, and resizes them linearly.
   - `apply()` multiplies a **CV_8UC3** image, and `feed()` takes all images at once ([exposure_compensate.cpp](https://raw.githubusercontent.com/opencv/opencv/4.10.0/modules/stitching/src/exposure_compensate.cpp), [.hpp](https://raw.githubusercontent.com/opencv/opencv/4.10.0/modules/stitching/include/opencv2/stitching/detail/exposure_compensate.hpp)).
   - OpenCV's own pipeline feeds compensators at the seam scale (`--seam_megapix 0.1` by default) and applies them at full scale; its default is `gain_blocks` ([stitching_detailed.py](https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/python/stitching_detailed.py)). Copy that pattern: feed downscaled 8-bit copies, then apply the gain maps yourself to 16-bit tiles.
4. **Multi-band blending, only where needed:**
   - Burt-Adelson splits each image into band-pass levels, blends each level with progressively blurred weights, and sums the result ([Burt & Adelson 1983](https://persci.mit.edu/pub_pdfs/spline83.pdf)). Brown & Lowe blend high frequencies over short distances and low frequencies over long ones, for example with 5 bands and σ = 5 px.
   - *Inference*: our stitcher can get most of the benefit with a **local two-band blend**. Split each tile into a low band (Gaussian, σ ≈ 32-64 px) and a high band (the tile minus its low band). Blend the low band over a wide ramp (about 4σ) and keep the existing 6 px seam for the high band. Memory stays at a few tiles; no full-mosaic pyramid is needed.

**Memory and time at about 1.5 GP:**
- **OpenCV `MultiBandBlender(try_gpu=False, num_bands=5, weight_type=CV_32F)`** allocates a full-size CV_16SC3 destination, its Laplacian pyramid and full-size weight pyramids ([blenders.cpp](https://raw.githubusercontent.com/opencv/opencv/4.10.0/modules/stitching/src/blenders.cpp), [blenders.hpp](https://raw.githubusercontent.com/opencv/opencv/4.10.0/modules/stitching/include/opencv2/stitching/detail/blenders.hpp)). *Inference*: that is roughly 20 GB at 1.5 GP. Use it on crops only.
- **enblend 4.2:** the default seam generator is graph-cut, masks are coarse by default, the level count runs from 1 to 29, and blending happens in CIELUV when an ICC profile is present ([man page](https://man.archlinux.org/man/enblend.1.en)).
  - One reported case: 160 × 25 MP 16-bit tiles into a 1.3 GP mosaic. enblend estimated 43,783 MB, was killed on 32 GB RAM plus 24 GB swap, and also hit "Maximum TIFF file size exceeded". The user ended up with Hugin's built-in blender, hard seams and BigTIFF ([community] [hugin-ptx](https://groups.google.com/g/hugin-ptx/c/LQG34H2SuDo/m/S8G3jrt_BAAJ)).
  - multiblend is far faster, but its author calls it a memory hog ([community] [2.0 announcement](https://groups.google.com/g/hugin-ptx/c/0yOq36ydCCM), [2011 thread](https://groups.google.com/g/hugin-ptx/c/sIIRsmWafqs)).
- **Assemble with pyvips.** It builds a demand-driven pipeline and streams small regions, so memory stays low ([libvips: how it works](https://www.libvips.org/API/8.17/how-it-works.html)). Correct tiles one at a time *(inference)*.

```python
import numpy as np
def solve_gains(pairs, n, sigma_n=10/255, sigma_g=0.1):
    """pairs: (i, j, mean of tile i over overlap, mean of tile j over same overlap, n_pixels), linear [0,1] data.
    Closed-form minimiser of Brown & Lowe 2007 eq. 29; run once per colour channel."""
    A = np.zeros((n, n)); b = np.zeros(n)
    for i, j, Iij, Iji, N in pairs:
        for p, q, Ip, Iq in ((i, j, Iij, Iji), (j, i, Iji, Iij)):
            A[p, p] += N * (2 * Ip * Ip / sigma_n**2 + 1 / sigma_g**2)
            A[p, q] -= N * 2 * Ip * Iq / sigma_n**2
            b[p] += N / sigma_g**2
    return np.linalg.solve(A, b)
```

## 5. What pro scanners and WSI pipelines do that hobby pipelines miss

- **Correct linear sensor data first.**
  - BaSiC's model is linear: flat-field × signal + dark-field ([Peng et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5472168/)). Slanted-edge analysis also needs linear data ([MTF Mapper](https://mtfmapper.blogspot.com/2018/02/device-profile-support.html)).
  - Use rawpy, which defaults to a BT.709 gamma of (2.222, 4.5) and 8-bit output: pass `gamma=(1,1), no_auto_bright=True, output_bps=16, user_wb=[...]` ([rawpy Params](https://letmaik.github.io/rawpy/api/rawpy.Params.html)). Alternatively, use RawTherapee or darktable CLI with a linear 16-bit TIFF output profile.
  - *Inference*: one scan is 2240 raw frames, tens of GB. Stack each position to a 16-bit linear TIFF right after capture, and keep raws only for test scans.
- **Lock the camera.**
  - Use M mode with fixed white balance, and disable ALO. Canon's ALO evens out contrast per image ([Canon](https://www.canon-europe.com/pro/infobank/auto-lighting-optimizer/)), and its "disable during manual exposure" option is on by default ([community copy of the 77D manual](https://www.manualslib.com/manual/1284604/Canon-Eos-77d.html?page=175)). Check it, because ALO alone could cause tile-to-tile tone steps in JPEGs.
  - In-camera lens corrections also add noise and edge emphasis, and are less effective without distance information ([Canon EOS 850D manual](https://cam.start.canon/en/C002/manual/html/UG-06_Shooting-1_0090.html)). Turn them off on tubes.
  - If you stay on JPEG, use a neutral picture style with sharpness Strength 0 (the scale runs 0-7, plus Fineness and Threshold) ([Canon manual, Picture Style](https://cam.start.canon/uk/C016/manual/html/UG-04_Shooting_0230.html)).
- **Calibrate and manage colour.** Digital pathology builds colour targets (stained patches, chart-based device profiles) and ICC workflows to make colour reproduction consistent ([Revie et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4334042)). For us, that means a chart-based camera matrix, conversion to sRGB, and an embedded ICC profile in the master and the pyramid.
- **Sharpen in stages.** Capture sharpening on the full-resolution file, output sharpening last, after resizing for the medium ([secondary] [Adobe](https://www.adobe.com/learn/photoshop/web/photoshop-sharpen-photos); the three-stage model is from Fraser & Schewe). *Inference* for us:
  1. flat-field;
  2. lateral CA correction;
  3. focus stack (per channel if it helps);
  4. deconvolve per tile with a position-dependent PSF;
  5. gain-match;
  6. stitch;
  7. global colour;
  8. output-sharpen only the downsampled pyramid levels.

  Never sharpen before stacking: focus measures favour halos and noise.
- **Run per-tile QC like WSI scanners.** Automatic QC flags blur, artefacts and outlier tiles ([HistoQC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6552675)). *Inference*: log per tile its sharpness (FRC or Tenengrad versus neighbours), mean gain, dust count and clipped fraction, and re-shoot outliers, such as a warped board outside the stack range.
- **Keep a lossless master.** Store a 16-bit BigTIFF with the µm/px scale in its resolution tags, and derive JPEG DZI or pyramidal TIFF files for viewing *(inference)*.
