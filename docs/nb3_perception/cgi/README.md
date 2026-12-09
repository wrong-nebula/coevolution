# Nano Banana 3: CGI / 3D prompt battery vs the NYPL metric mesh

A follow-up to the [perception eval](../README.md), on the same two photos and the same calibrated 12 cm TSDF mesh.
- **016:** oblique, with a bus in front; it shows only the left half of the facade.
- **017:** frontal on the central portico.

It tests seven prompts a CGI pipeline would want:
- intrinsic albedo and shading;
- ambient occlusion;
- physical materials;
- an orthographic elevation;
- a novel view;
- a photo rendered from the mesh's own normal map.

![NB3 CGI battery](nb3_cgi.jpg)

## How the images were made

The images were made on 2026-12-09 at **gemini.google.com**, using the Images tool at 16:9 (017) and 3:2 (016).

Each photo had one chat. Follow-ups started with "New task on the ORIGINAL photo I attached in my first message (not on any image you generated)"; the exact texts are in [prompts.json](prompts.json).

Gemini's full-size download hangs for some images (HTTP 400 from its own fetch), which affected two of them:
- `017/render_from_normals.jpg` was fetched from the image's signed URL instead;
- `017/elevation_screen.png` is a 720 px screen capture.

The mesh references are rendered from the calibrated poses with Jolteon's BVH:
- AO is ray-traced from every mesh pixel (32 cosine rays; 2, 5 and 10 m reach);
- normal renders follow the prompt's colour contract;
- 017↔016 point correspondences: 247k visible in both views (depth test 0.30 m), of which 112k are library pixels in both segmentations;
- an orthographic front render along the dominant facade normal;
- renders from the novel-view target poses.

## Results

| prompt | score | baseline | verdict |
|---|---|---|---|
| **ambient occlusion** | Spearman ρ vs mesh AO10 (blur 12): **0.53** (016), **0.40** (017) | photo luminance 0.31 / 0.20 | about twice the photo baseline; reads like a clay render |
| **shading** (017) | ρ vs mesh AO10 0.33; albedo × shading vs photo luminance **r = 0.91** | albedo alone 0.83 | self-consistent decomposition |
| **albedo** | cross-view log-luminance MAD **0.162 → 0.122**, chroma 0.022 → 0.017 (blur 4) | raw photos | views agree better, but contrast drops 31–35 % and cross-view r 0.61 → 0.52; delighting partial (ρ vs mesh AO10 at blur 4: 0.17 → 0.16 on 017) |
| **materials** (017) | 96 % of pixels within 40 RGB of a legend colour; vs NB3's own semantics: library→stone 92 %, trees→vegetation 98 %, people→fabric 97 %, sky→sky 100 % | — | clean and consistent; banners → fabric, lunettes → glass, lanterns → metal |
| **elevation** (016) | full symmetric rectified facade on white; uniform-scale fit to mesh ortho depth r = 0.60; arch height/width 2.35 | mesh 2.0–2.35, 017 photo 2.1–2.28 | proportions within the references' spread; right half invented by symmetry |
| **elevation** (017) | not rectified: a clean plate (people, banners, poles, trees, bus removed) in the photo's own framing | — | fails the "orthographic" part |
| **novel view** (017, 30° orbit) | no image in 3 runs | — | see below |
| **render from normals** (017 mesh normals as the only input) | edges vs input **r = 0.43–0.44** at 0 px shift; registered to the real photo: edges **r = 0.28 / 0.36** (blur 2 / 4), luminance 0.46 | bare normal map under the same warp: 0.01 / 0.03 | follows the scan exactly and adds the real building's detail |

### Notes

- **Render from normals:**
  - **Fidelity to the scan:** NB3 keeps the scan's silhouette literally. The clutter fused into the 12 cm scan at both ends becomes sculpted marble rubble, and it does not add the central pediment the scan lacks.
  - **What it adds:** inside the portico it adds the six attic statues, the inscription, lanterns, doors and niche figures. They line up with the real photo; the bare geometry's edges do not.
  - **Caveat:** the prompt names the building, so this measures fusing knowledge with geometry, not detail inferred from normals alone.
  - **Calibration offset:** registering needed only a ~20 px shift (scale 1.00). That offset sits between the mesh's 017 calibration and the photo: NB3's render is at 0 px against its input.
- **Elevation proportions:** a per-axis fit cannot pin the aspect ratio (sy/sx 0.78–0.99 depending on blur). The arch ratios were therefore measured by hand on the elevation, the mesh's orthographic depth and the 017 photo (`elevation_scores.json` → `hand_measured`).
- **Novel view:** no image came back.
  - Prompt v1 contradicted itself: "to the right (clockwise seen from above)" moves the camera left. v2 fixes this.
  - All three runs (v1 twice, v2 once) ended without an image, the browser logging QUIC resets while the machine was heavily loaded.
  - Gemini's visible thinking showed it checking its own geometry ("Diagnosing Insufficient Angular Rotation", "Assessing Facade Foreshortening Geometry").
  - The target-pose mesh render (`refs/nv_ccw30_normals.png`) is ready for a rerun: the portico should shrink to 0.876× its width and show its right flank.
- **Gemini model choice:** with the Neon model ("Deeper analysis"), render-from-normals self-verified for about 3 min and returned nothing, twice. One retry with Hydrogen ("Everyday help") returned in about 1 min. The image model was Nano Banana 3 throughout.

## Takeaways

- **AO and shading** are the most directly useful outputs. They track the mesh's ray-traced AO about twice as well as the photo does, and need no geometry. They are a cheap occlusion prior wherever the mesh is too coarse.
- **Materials** are clean enough to use as labels as they are, for example to drive per-material shading or to mask glass from the splat.
- **Albedo** flattens more than it delights. Use it for colour consistency across views, not as a physically correct base colour.
- **Render from normals** is the strongest result for a mesh pipeline. A coarse scan becomes a photoreal, pixel-aligned image of the real building, useful as texture or detail guidance on a 12 cm mesh. It inherits the scan's holes and clutter, though, so the scan should be cleaned first.
- **Elevations** work from an oblique photo, but are invented where the photo shows nothing. From a frontal photo NB3 returns a clean plate instead.

## Files

```
016/  albedo.jpg ao.jpg elevation.jpg                           NB3 outputs (as downloaded)
017/  albedo.jpg shading.jpg ao.jpg materials.jpg               NB3 outputs (as downloaded)
      render_from_normals.jpg  elevation_screen.png
      materials_decoded.png    decoded material classes (materials_decoded.npy: cache, git-ignored)
refs/ *_mesh_normals.png       mesh normals in the prompt's convention (017's is the render-from-normals input)
      ortho_front8.png ortho_front30.png   orthographic front render (rays start 8 / 30 m before the wall)
      nv_ccw30_normals.png nv_cw30_normals.png novel_view_ref.json   novel-view targets (camera right / left)
      *_ao.npz corr_017_to_016.npz ortho.npz   caches, git-ignored, rebuilt by `refs`
albedo_consistency.json ao_scores.json materials_scores.json elevation_scores.json r2n_scores.json
prompts.json      prompts as typed into the Gemini app, material legend, notes
nb3_cgi.jpg       the sheet above
```

## Reproduce ($0, no API calls)

This needs the perception eval's per-photo caches (`../<stem>/photo.png gt.npz decoded.npz`). Run `nb3_perception_eval.py` first. The `refs` step takes about a minute on Jolteon's BVH.

```bash
python3 coevolution/nb3_cgi_eval.py refs     # mesh AO, normal renders, correspondences, ortho, novel-view targets
python3 coevolution/nb3_cgi_eval.py score    # the five JSONs (elevation and render-from-normals fits take a few minutes)
python3 coevolution/nb3_cgi_eval.py figure   # nb3_cgi.jpg
python3 -m pytest coevolution/test_nb3_cgi.py -q
```
