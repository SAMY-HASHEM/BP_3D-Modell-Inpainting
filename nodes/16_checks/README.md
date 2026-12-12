# 16 Checks

| | |
|---|---|
| Node | 16 Checks |
| Group | Model generation |
| What we do | Did the masked place really change, did the model grow (the head swam in the bodysuit)? Else another seed, or the original back. |
| What is inside | slicer_steps.py (size_check / changed share) |
| Address | scripts/pipeline/slicer_steps.py |
| Goes in | the model before and after |
| Comes out | changed share and size check: keep it, another seed, or the original back |
| Last change | 2026-11-25 |
