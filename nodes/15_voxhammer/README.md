# 15 VoxHammer

| | |
|---|---|
| Node | 15 VoxHammer |
| Group | Model generation |
| What we do | The model read back into TRELLIS.2's latents, inverted (scripts/inpainting/inversion.py), the mask made new with key-value injection; a free zone of empty space to grow into, or the body's structure kept for tight objects. |
| What is inside | inpaint.py (--method inversion --free / --keep-structure) |
| Address | scripts/inpainting/inpaint.py |
| Goes in | the model, the mask, the guide picture, the original's picture |
| Comes out | the model with the object inside |
| Last change | 2026-11-25 |
