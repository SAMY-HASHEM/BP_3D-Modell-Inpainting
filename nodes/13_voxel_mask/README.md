# 13 Voxel mask

| | |
|---|---|
| Node | 13 Voxel mask |
| Group | Model generation |
| What we do | On TRELLIS.2's 64^3 grid: each view votes for the voxels it sees; whole smooth sections by the skeleton (vest, leg columns), filled solid. |
| What is inside | slicer_steps.py (voxel_mask_from_views / section_mask) |
| Address | scripts/pipeline/slicer_steps.py |
| Goes in | the 2D masks, the cameras, the skeleton sections |
| Comes out | the solid mask on TRELLIS.2's 64^3 grid |
| Last change | 2026-11-25 |
