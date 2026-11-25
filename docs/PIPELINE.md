# The pipeline in stages

From pictures (or a turntable video) to a finished, rigged 3D model, one stage at a time; each stage has one tool we
use by default and what else was tried (Nov 23, 2026, on the motorcycle girl, the Plague Knight, Erik's bust). Every
GPU stage runs on both machines (the hardware profiles: [HOW-TO.md](HOW-TO.md#your-pc-24-gb-or-the-server-48-gb-the-hardware-profiles)).

All of it in one command (each stage skipped when its result is there):

```bash
python scripts/pipeline/make_model.py --video painted.mp4 --grey-video clay.mp4 --frames 108 199 58 149 \
    --out outputs/x --parts "skin=noise:0.35:0.012" "cloth=cotton_jersey:0.6:0.03" [--retopo] [--rig]
python scripts/pipeline/make_model.py --pictures front.png side.png back.png --out outputs/y
```

```
pictures / video ─► 1 views ─► 2 cut-out ─► 3 de-light ─► 4 shape ─► 5 detail ─► 6 retopology ─► 7 colours ─► 8 surface detail ─► 9 rig
                                                                                                                         └─► check at every stage
```

| # | Stage | Default (script) | Models | Also tried | Verdict |
|---|---|---|---|---|---|
| 1 | **Views** | `views_from_video.py`; the outline's width finds front / side / back in a turntable | — | evenly spaced frames | a turn is not evenly fast (the motorcycle girl: side to side 87 frames one way, 163 the other) |
| 2 | **Cut-out** | `views_from_video.py --cutout`, `delight.py` | RMBG-2.0 | — | the biggest part kept: text, stamps, stones on the floor go |
| 3 | **De-light** | `delight.py` (colour / clay render, in linear light) | — | IC-Light (not downloaded) | with a clay render of the same views it is exact: base colour +31 %, fake metal a third |
| 4 | **Shape** | `multi_image.py --shape-only grey --colour-only de-lit` (TRELLIS.2, 1536); faces: `compare_pixal3d.py` (Pixal3D) | TRELLIS.2-4B, Pixal3D | Hi3D, B (colour views for the shape) | grey views give the sharpest shape; Pixal3D the best faces |
| 5 | **Detail** | `paint_front.py --closeup`, `swap_head.py` | — | — | a face or a crown painted from a close-up; a head made alone |
| 6 | **Retopology** | `retopo.py` (a closed outer skin by `skin_surface.py` → Instant Meshes → onto the original surface → UVs → colours baked) | Instant Meshes | QuadriFlow (hung), Blender's voxel remesh (lace on TRELLIS.2's open 1536 patches) | the knight made in one go 940 k → 36 k quads, the motorcycle girl 960 k → 55 k (thin parts too now; the bake smears a little at thin edges); for a character **after** rigging: `transfer_rig.py` (grip PASS on the quads, thumb included) |
| 7 | **Colours** | the shape stage's own (de-lit views); `merge_textures.py` with MV-Adapter's | TRELLIS.2, MV-Adapter (SDXL) | `texture_mesh.py` (TRELLIS.2 texturing), `paint_views.py` (photos projected: ghosted) | the merge: the faithful colours with MV-Adapter's crisp detail |
| 7a | | `texture_mvadapter.py --text "$(describe_colours.py views)"` | MV-Adapter, Qwen3-VL-8B | the front picture alone (a green bike) | the view showing the most plus a colour description |
| 8 | **Surface detail** | `detail_normals.py --parts "face=noise:0.35:0.012" "veil=caban:0.8:0.03"` | Poly Haven CC0 maps (`local_ai_models/detail_maps`), Grounding DINO + SAM 2.1 for the parts | votes per texel (speckled) | as artists do it (Marmoset detail normals): Erik's face got a stone grain, the veil a weave; the parts voted per face from 9 views |
| 9 | **Rig** | `rig_from_glb.py` (rig head + `fit_hands.py`), `hold_item.py` | our rig head | UniRig, GEM-X joints on pictures | hands fitted to the mesh; the grip checked on the skin |

## Lessons from Erik's bust (one picture, fine detail)

- TRELLIS.2 1536 beat Pixal3D on it: the whole crown in 3D, the face sharper (Pixal3D won on the girl's face alone).
- The seed decides the face: three seeds of the one picture gave three faces (one close to the sculpt, one doll-like,
  one with an eye missing). Next: a few seeds at 1024 (~4 min each), scored, the best one made at 1536.
- Partial views hurt: two video frames whose crown was cut off by the picture's edge tore the hood into strips.
  Only whole views for the shape; close-ups for detail (paint_front.py --closeup, picture_normals.py).

## Lessons from Malenia (one 3/4 picture + its grey render, a whole statue)

- The hardest so far: thin sword, a ring of spikes, flying hair, a torn cape; one picture from the side-front.
- `make_model.py --pictures colour.png --grey grey.png --seeds 3 --parts auto` made her in 38 min (3 seeds at 1024, the
  best at 1536, MV-Adapter, merge, detail); `--seed 2` alone in 20 min.
- The seed turns the figure: TRELLIS.2 put the 3/4 picture's front at a different angle for each seed. The score's
  camera search started at the front (±50°) only and gave seed 0 an outline of 0.79; searched all around (`any`,
  now the default for one picture) 0.866. Seeds: 0 → 0.866, 2 → 0.852, 1 → 0.676 (seed 1 also looks worst).
  Erik's seeds scored the same either way (his front was already the right camera).
- Seed 0 (scored best) and seed 2 look about as good; seed 2 has the fuller hair and cape, seed 0 the cleaner front.
- The automatic parts (Qwen3-VL) found helmet, boots, sword, cape; the hair and the ring got no detail map.
- Pixal3D (`--shaper pixal3d`, 14 min in one go) follows the picture's pose most closely: outline 0.939 against
  TRELLIS.2's 0.861 (seed 2) and 0.794 (seed 0; scores on the one picture, which Pixal3D is built from, so not a fair
  hold-out). It left the cape's back black; MV-Adapter painted it red.
- MV-Adapter's UVAtlas refuses non-manifold meshes (Pixal3D's): the mesh's own UVs are used then.
- Every retopology so far came out inside out (Instant Meshes; volume < 0), so the bake's rays went inward and thin
  parts took their other side's colour (Malenia's red cape black): the quads are now turned outward.
- The retopology's colour is baked twice (short rays, then long ones where the short missed: 5-10 % of the surface)
  into larger UV islands packed tighter: the texture used 13 % -> 43 % (motorcycle girl), 62 % (knight). The knight
  redone with all of it: 37 k quads, the rig carried over, the axe grip PASS (Sciebo knight_axe v16).
- A finer skin (voxel 2 instead of 3) split the motorcycle girl's hair into more strands but tore it: 3 stays.

## The Slicer: a character in layers, from the inside to the outside (Nov 24)

One picture of a character becomes its layers, each made alone and lined up with the others: the page
`scripts/pipeline/slicer_page.py` (a chat on the left, the 3D on the right), the worker `slicer_worker.py` (one
model on the GPU at a time), the plan `slicer_plan.py`, the pictures `slicer_pictures.py`, the eyes `slicer_eyes.py`,
pieces worn on the body `slicer_worn.py`. How to use it: HOW-TO, "The Slicer".

| Step | How | Why (what went wrong before) |
|---|---|---|
| 00 A-pose | Qwen-Image-Edit 2511 from the upload: a wide A-pose (feet 1.5 shoulder widths apart), then a detail pass in the figure's own shape | the reference everything is cut from (no 3D). Close legs merged the thighs and the bottom in 3D; from a photo the model paints a square, the figure only 900 px tall |
| 01 base body | the A-pose's own body as a matte grey shop mannequin (grey picture), then her skin colour (measured on the face) with realistic skin painted on top, front and back the same tone | on skin the edit model drew nipples whatever the words said (6 of 6); a mannequin has no anatomy (checked by Qwen3-VL on a close-up of the chest; asked about the whole body it said yes to all) |
| pieces | Qwen3-VL boxes the piece on the A-pose, SAM 2.1 cuts its real pixels, the edit model only completes what was hidden, a size/offset search puts it back; visible pixels stay the A-pose's, cut-outs stay open | "keep only the hair" kept the whole outfit; the completion drew a red heart over the corset's cut-out |
| bald head, hair | the A-pose made bald, the head cut out and its neck completed; the hair with what is worn on the head as one piece | |
| eyes | found on the A-pose, the iris colour measured, two round eyeballs with a painted iris | a generated mesh is never round |
| every step | two pictures (coloured for the colours, grey clay for the shape), front and back, filling their picture at 2048 (Real-ESRGAN x4), their place on the A-pose in frame.json | one picture: TRELLIS.2 guessed the back (the base body's back flat, its bottom glued; the corset a front shell) |
| 3D | make_model.py with front + back; the base body without MV-Adapter, its skin matched to its pictures | the MV-Adapter merge made the even skin blotchy, the de-lit skin came out darker and redder |

Pieces worn on the body (the user's idea): a hollow piece alone leaves TRELLIS.2 to guess its inside; worn on the
base body's part under it, the shape is clear and the body part snaps it onto the base body in 3D (ICP), then the
body is cut away. Composed from the two pictures the legs and the leggings were a few pixels apart (skin beside
them): the base body is dressed by the edit model with the piece's picture as the reference instead.

### The Slicer, step by step (Nov 25, `scripts/pipeline/slicer_steps.py`)

The user leads one step at a time; every step's pictures go into the project's chat on the page. Every step makes
three views (front, side, back), without lamp light, and the shape comes first (grey), the colour at the very end.
Objects are made from the inside to the outside and put on the rigged base body.

| Term | Meaning |
|---|---|
| **Source pictures** | the uploaded pictures of the character (the gunner: #1 front, #2 back) |
| **A-pose** | the character alone in a wide A-pose (arms 45°, legs apart), front, side and back, without light; the back made with the front as reference and checked to keep its pose (the demon's back had narrower legs and other heels: TRELLIS.2 folded the surface) |
| **Base body** | the same body bare, uncoloured grey, bald, smooth (no nipples, no genitals): what everything is built on |
| **Grey / clay** | uncoloured, for the shape; colour only at the very end |
| **No light** | no lamp light or shadow drawn into the pictures; the 3D program adds light later |
| **Edit model** | Qwen-Image-Edit 2511 (local, ComfyUI): makes and changes pictures (generated) |
| **Reference** | a second picture the edit model copies the look from (the original for the bodysuit) |
| **Multi-diffusion** | TRELLIS.2 with several views (front, side, back) at once for one model (`make_model.py --pictures front side back`) |
| **Rig / skeleton** | 22 body bones and 30 finger bones in the base body (the rig head, `rig_from_glb.py`), every point weighted to its bones |
| **Major parts** | upper body, lower body, face (last) |
| **Object** | one piece of a major part; upper body: body with its tight clothes, neck with its accessories, hands, jacket |
| **12 views** | the 3D base body from the 4 main directions (level), 4 diagonals from 45° above and 4 from 45° below; the ones from below see between the legs, under the bottom, the crotch |
| **Before** | photos of the existing 3D base body from the 12 views (rasterised, not generated; every camera known exactly) |
| **After** | the same photos with the object put on (generated) |
| **Line-up** | each after moved and scaled (height and width apart) onto its before by the outline (BiRefNet): the edit model shifts and stretches (thin side views came back 7-10 % taller) |
| **Green marking** | the edit model paints the object flat green in each after; by brightness, a shaded leg passed for black cloth |
| **2D mask** | per view: where the object is (the green) |
| **Voxel** | one cube of TRELLIS.2's 64 x 64 x 64 grid around the model (placed as `inpaint.py`'s Placement), about 1.5 cm on a body |
| **Visibility vote** | each view votes only for the voxels on the surface it sees (by the photo's depth); a voxel is in when 60 % of the views that see it say yes (asking every view, also where the voxel is hidden, lost the bottom and the crotch) |
| **Solid mask** | the voted surface closed across small gaps, filled inside, one piece: the object and the body under it |
| **Mask GLB** | the mask for Blender: `body_remade_red`, `body_kept_grey`, `mask_voxels` |
| **Read back / encode** | the existing 3D model turned into TRELLIS.2's own form (latents: structure, shape, colours) |
| **Inversion** | TRELLIS.2's steps run backwards from the existing model to noise, its path recorded (VoxHammer, `inversion.py`) |
| **Regenerate** | forward again: outside the mask the recorded path (unchanged), inside made new after the picture |
| **Key-value injection** | in every step the new area attends to the exact original around it, so it fits and joins it |
| **Masked area** | generated entirely new, occupancy too: it can come out bigger or smaller (new pieces floating loose are dropped) |
| **Free zone** (`--free N`) | empty space within N voxels around the mask where the new object may also grow, connected to it; nothing that exists there changes (a jacket stands off the body) |
| **Soft edge** (`--soft N`) | a border of N voxels where old and new blend, so the seam does not show |
| **Kept area** | everything outside the mask: exactly the original |
| **Albedo / light-free colours** | colours with the light taken out (colour / clay shading), painted onto the finished shapes at the end |
| **Assembled** | all parts on the base body in the page's 3D view, placed by its frame and bones |

## The numbers (`scripts/tools/score_model.py`)

The motorcycle girl's models against her de-lit front, side and back (outline: intersection over union; colour: median
CIELAB distance; sharpness: fine detail against the photo's):

| model | outline | colour ΔE | sharpness |
|---|---|---|---|
| A (grey shape, 1024) | 0.844 | 26.7 | 0.58 |
| B (colour views for the shape) | 0.833 | 25.6 | 0.53 |
| A at 1536 | 0.841 | 25.6 | 0.67 |
| N4 (de-lit colours, 1536) | 0.841 | 23.3 | 0.74 |
| TRELLIS.2 texturing | 0.840 | 24.7 | 0.67 |
| MV-Adapter, side view + text | 0.841 | 23.9 | 1.30 |
| **merged** (N4 + MV-Adapter) | 0.841 | **23.2** | **1.45** |
| merged, the text by Qwen3-VL | 0.840 | 23.4 | 1.43 |

(The photo painter's 16.3 does not count: it was scored on the very pictures it projected.)

## Models and licences

All local; nothing in a cloud. Downloaded on the home PC where the server can't reach the files (Hugging Face's and
GitHub's file servers): MV-Adapter + SDXL (11 GB), Instant Meshes.

| Model | Licence | Size | GPU (24 GB PC) |
|---|---|---|---|
| TRELLIS.2-4B (generate, texture) | MIT | 16 GB | 3-7 GB (low VRAM) |
| Pixal3D | its own (research) | 43 GB | 14-20 GB (low VRAM) |
| MV-Adapter ig2mv + SDXL base + VAE fp16 | Apache-2.0, OpenRAIL++, MIT | 11 GB | 15.5 GB |
| Qwen3-VL-8B | Apache-2.0 | 17 GB | ~18 GB |
| RMBG-2.0, SAM 2.1, Grounding DINO, Real-ESRGAN | CC BY-NC (RMBG), Apache-2.0 | 3 GB | small |
| Instant Meshes | BSD | 3 MB | CPU |
| Poly Haven detail maps (12 materials) | CC0 | 0.5 GB | — |
| Hunyuan3D-Paint 2.1 | **not used**: its licence excludes the EU | | |

## The motorcycle girl, all ten models

Sciebo `motorcycle_girl_2026-11-23/v17_ALL_10_models_same_angles.jpg`: the same three angles for every model made;
best: the merge of the de-lit colours (N4) and MV-Adapter's (`v19_MERGED_best`).
