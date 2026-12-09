# Nano Banana 3 promptable perception vs the NYPL metric mesh

A test of Google's [Promptable Visual Perception with Nano Banana 3](https://aistudio.google.com/learn/visual-perception-with-nano-banana-3) guide on two real crowd photos of the New York Public Library.
- **What the model returns:** segmentation, metric depth and surface normals, each as an RGB image.
- **What it is scored against:** the metric 12 cm TSDF mesh, rendered from each photo's calibrated pose.
- **The occluder test:** the mesh holds only the building and the ground. On pixels hidden by a bus, a tree or a crowd, it is therefore the ground truth for prompts that ask the model to see through those occluders.

![NB3 vs mesh](nb3_vs_mesh.jpg)

## How the images were made

The images were made on 2026-12-09 at **gemini.google.com**, using the Images tool and the 16:9 / 3:2 aspect setting.
- **One chat per photo:** the photo was pasted with the first prompt.
- **Follow-up prompts:** they point back at the original photo, since in a chat the model otherwise edits its own last image.
- **Prompts:** both the app and API versions are in [`prompts.json`](prompts.json).
- **Format:** the downloads are JPEG (2496×1664 and 2720×1530), not lossless PNG. The palette and Hilbert depth codes still decode reliably: 0.5–1.9% of segmentation pixels miss the legend.
- **Model:** the app does not name the image model that answered. We assume it is Nano Banana 3.
- **Errors:** once, the app answered "I seem to be encountering an error". Resending the prompt worked.

The API routes were tried first, but every account was out of credit:
- OpenRouter: 402;
- the `gemini-api` CLI: prepaid credits depleted;
- AI Studio: daily quota.

`nb3_perception_eval.py` keeps both API backends, but neither has produced an image end to end.

## Prompts

| Task | Prompt |
|---|---|
| `seg` | 8-class palette: library, other buildings, sky, vehicles, people, trees, ground, poles/signs |
| `depth_plain` | far-scene 10× Hilbert colormap (red 8 m … violet 116 m … white ∞) |
| `depth_clear` | same, plus "every vehicle, person, tree and pole has disappeared" |
| `normals_plain` | camera-space normals, OpenGL frame |
| `normals_clear` | same, with the occluders removed |

## Results

### How the metrics are computed

- **Regions:** pixels the mesh covers, split by the NB3 segmentation into:
  - *visible building+ground*;
  - *hidden behind occluders*, meaning vehicles, people, trees or poles.
- **Depth scale:** depth is compared after one median scale factor per region. NB3's absolute scale is consistently short.
- **Depth score:** the score is the median absolute error in metres. Next to it is the error of a **constant guess** at the mesh's median depth. On a frontal facade the mesh spans only a few metres, so a constant already scores δ1 ≈ 1.
- **Sky outliers:** pixels that NB3 paints as sky (beyond 400 m) are counted and left out. They are where the mesh bulges above the roofline.

### Photo 016 (telephoto, fx 2430 px, mesh 64–102 m away)

| | Plain | Occluders removed | Constant guess |
|---|---|---|---|
| Absolute scale (mesh ÷ NB3, all mesh px) | ×2.03 | ×1.64 | |
| Visible: median error after scaling | 2.81 m (δ1 0.978) | 2.40 m (δ1 0.999) | 10.1 m (δ1 0.905) |
| Hidden behind bus/trees: median error | 9.47 m (δ1 0.622) | **2.35 m (δ1 0.933)** | 6.88 m (δ1 0.918) |
| Hidden: rank correlation with mesh | 0.12 | 0.82 | |
| Normals, visible: orientation bias | 4.5° | 3.1° | |

On 016 NB3 wins clearly. With the occluders removed, it rebuilds the steps, balustrade and urns behind the bus at close to the right depth.

### Photo 017 (frontal, fx 1100 px, mesh 53–65 m away)

| | Plain | Occluders removed | Constant guess |
|---|---|---|---|
| Absolute scale | ×2.00 | ×1.55 | |
| Visible: median error after scaling | 7.27 m (δ1 0.558) | 7.23 m (δ1 0.785) | 2.11 m (δ1 0.995) |
| Hidden behind crowd/trees/poles | 10.38 m | 2.39 m | 1.23 m |
| Normals, visible: orientation bias | 14.3° | 15.1° | |
| Normals, hidden: median error per pixel / smoothed | 44.9° / 29.0° | **34.4° / 24.8°** | |

On 017 NB3 loses on depth:
- **Depth relief:** NB3 puts the central portico about 1.4× nearer than the wings, while the mesh says about 1.1×. No single scale fixes that.
- **Normals bias:** the 14–15° bias comes from the photo, not from NB3. The calibration pitches the camera about 10° up with fx ≠ fy by 10%, yet the verticals in the photo are parallel. The photo looks perspective-corrected after capture, so NB3 reads the facade as facing the camera, while the mesh, seen through the pitched pose, tilts 10°.

### Normals

The per-pixel errors are about 40° median, but they mostly measure the mesh. At 60–80 m the 12 cm TSDF facade is faceted, spreading 35° around its own plane, while NB3's normals are clean. Averaged over 31 px boxes (about 1–2 m on the facade), the median error is 24–26° on visible pixels.

## Takeaways

- **Segmentation:** usable as is, including thin poles, individual people and lamp globes.
- **Occluder removal:** this is the most interesting capability for this pipeline. It gives a plausible depth and normal fill behind buses, trees and crowds, which the mesh, or a 2DGS prior, could use where no view sees the facade.
- **Absolute depth:** never trust NB3's absolute depth. It is 1.5–2× short on both photos. It needs a scale, and on frontal views probably a shift, from the calibrated poses or the mesh.
- **Relief:** on flat frontal facades the relief can be badly off. On oblique views it is good.

## Follow-up: CGI / 3D prompts

[cgi/README.md](cgi/README.md) tests albedo, shading, AO, materials, orthographic elevation, novel view and render-from-normals on the same photos and mesh. In short:
- AO tracks the mesh's ray-traced AO about twice as well as the photo does.
- The material map agrees with NB3's own segmentation (92–100 % per class).
- From the mesh's normal map alone, NB3 renders a photoreal image pixel-aligned to the scan, whose added detail lines up with the real photo.

## Files

```
016_flk_51128487556/, 017_flk_51396225599/
  seg.jpg depth_plain.jpg depth_clear.jpg normals_plain.jpg normals_clear.jpg   NB3 outputs (as downloaded)
  <task>.json     source of each image
  report.json     all scores (depth: metric / scaled / robust scale+shift / constant baseline; normals: per pixel, smoothed, bias)
  photo.png gt.npz decoded.npz   caches, git-ignored, rebuilt by the eval script
prompts.json      palette, API prompts, and the prompts as typed into the Gemini app
nb3_vs_mesh.jpg   the sheet above
```

## Reproduce ($0, no API calls)

The script reads the photos and the hero mesh/poses from `$CONDUCTOR_DIR/kit/runs`. You can override them with `NB3_IMAGE_DIR` and `NB3_HERO_DIR`. The mesh render uses Jolteon's BVH when it is available (about 20 s per photo).

```bash
python3 coevolution/nb3_perception_eval.py --images 016_flk_51128487556.jpg 017_flk_51396225599.jpg
python3 coevolution/nb3_figure.py 016_flk_51128487556 017_flk_51396225599
python3 -m pytest coevolution/test_nb3_decoders.py -q
```

To score a new photo, save the Gemini app's full-size downloads as `<stem>/<task>.jpg`, then run with `--images <stem>.jpg`. The decoders in `coevolution/nb3_decoders.py` are a re-implementation of the guide's decoding math:
- a palette for segmentation;
- for depth, a rounded-corner Hilbert path with an inverse Barron power transform;
- for normals, RGB mapped to XYZ in the OpenGL camera frame.
