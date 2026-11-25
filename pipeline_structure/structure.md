# Pipeline structure

Built 2026-11-26T00:01:24 from the folders and pipeline/scenario.json (commit 29d9b4d 2026-11-25 build_structure.py: snapshots and structure.md only from the commit hook (--snapshot); opening the ma).

```mermaid
flowchart TD
  user{"User: Do you already have a 3D model?"}
  subgraph 1_model_generation["1 Model generation"]
    1_0["1.0 pictures"]
    1_1["1.1 views"]
    1_2["1.2 cut out"]
    1_3["1.3 de light"]
    1_4["1.4 shape"]
    1_5["1.5 detail"]
    1_6["1.6 retopology"]
    1_7["1.7 colours"]
    1_8["1.8 surface detail"]
    1_9["1.9 rig"]
  end
  2_0["2.0 import"]
  rigged{"Rigged?: Does the uploaded model have a skeleton?"}
  1_9_again["1.9 rig (same node)"]
  ready(["A rigged model, ready to edit"])
  subgraph 2_inpainting["2 Inpainting"]
    2_1["2.1 edit request"]
    2_2["2.2 centre point"]
    step_2_3["2.3a cube area<br/>2.3b voxel mask<br/>2.3c manual correction<br/>2.3d protected mask<br/>2.3e mask file"]
    step_2_4["2.4a views<br/>2.4b put on<br/>2.4c picture swap<br/>2.4d line up<br/>2.4e marking"]
    step_2_5["2.5a encode<br/>2.5b inversion<br/>2.5c place part"]
    2_6["2.6 colours"]
    again{"Another part?"}
  end
  end(["The finished model"])
  user -- "No: make the model first" --> 1_0
  1_0 --> 1_1
  1_1 --> 1_2
  1_2 --> 1_3
  1_3 --> 1_4
  1_4 --> 1_5
  1_5 --> 1_6
  1_6 --> 1_7
  1_7 --> 1_8
  1_8 --> 1_9
  user -- "Yes: inpaint it right away" --> 2_0
  2_0 --> rigged
  rigged -- "no: rig it" --> 1_9_again
  1_9 --> ready
  rigged -- "yes" --> ready
  1_9_again --> ready
  ready --> 2_1
  2_1 --> 2_2
  2_2 --> step_2_3
  step_2_3 --> step_2_4
  step_2_4 --> step_2_5
  step_2_5 --> again
  again -. "yes: the next part" .-> 2_1
  again -- "no: finish" --> 2_6
  2_6 --> end
```

## Model generation

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 1.0 pictures | picture_from_prompt.py, picture_generation.py, picture_steps.py, picture_tools.py | — | 33.7 GB | yes | 2026-11-25 |
| 1.1 views | organise_pictures.py, sort_pictures.py, views_from_picture.py, views_from_video.py | — | — | yes | 2026-11-25 |
| 1.2 cut out | — | — | — | yes | 2026-11-25 |
| 1.3 de light | delight.py | — | — | yes | 2026-11-25 |
| 1.4 shape | compare_pixal3d.py, compare_pixal3d_mv.py, generate.py, multi_image.py, pick_seed.py | correct.py, judge.py, score_model.py | 45.7 GB | yes | 2026-11-25 |
| 1.5 detail | paint_front.py, swap_head.py | — | — | yes | 2026-11-25 |
| 1.6 retopology | fix_normals.py, retopo.py, skin_surface.py | — | 0.0 GB | yes | 2026-11-25 |
| 1.7 colours | albedo.py, describe_colours.py, merge_textures.py, paint_views.py, project_texture.py, texture_mesh.py, texture_mvadapter.py | — | 10.9 GB | yes | 2026-11-25 |
| 1.8 surface detail | detail_normals.py, picture_normals.py | — | 0.6 GB | yes | 2026-11-25 |
| 1.9 rig | fit_hands.py, hold_item.py, install_gemx.sh, motion_from_video.py, motion_to_rig.py, motion_track.py, render_video.py, rig.sh, rig_data.py, rig_from_glb.py, rig_head.py, rig_parts.py, rig_parts_picture.py, rig_picture.py, rig_views.py, transfer_rig.py, wave_demo.py | — | 0.2 GB | yes | 2026-11-25 |

## Inpainting

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 2.0 import | import_model.py | import_check.py | — | yes | 2026-11-25 |
| 2.1 edit request | edit_request.py | request_check.py | — | yes | 2026-11-25 |
| 2.2 centre point | centre_point.py | centre_check.py | — | yes | 2026-11-25 |
| 2.3a cube area | cube_area.py | cube_check.py | — | yes | 2026-11-25 |
| 2.3b voxel mask | voxel_mask.py | — | — | yes | 2026-11-25 |
| 2.3c manual correction | cut_part.py, find_part.py | — | 1.8 GB | yes | 2026-11-25 |
| 2.3d protected mask | — | — | — | yes | 2026-11-25 |
| 2.3e mask file | mask_file.py | — | — | yes | 2026-11-25 |
| 2.4a views | views12.py | — | — | yes | 2026-11-25 |
| 2.4b put on | put_on.py | — | — | yes | 2026-11-25 |
| 2.4c picture swap | make_edit.py | edit_check.py, picture_check.py | — | yes | 2026-11-25 |
| 2.4d line up | line_up.py | — | — | yes | 2026-11-25 |
| 2.4e marking | marking.py | — | — | yes | 2026-11-25 |
| 2.5a encode | — | — | — | yes | 2026-11-25 |
| 2.5b inversion | inpaint.py, inversion.py | change_check.py, edit_judge.py, grid_judge.py, size_check.py | — | yes | 2026-11-25 |
| 2.5c place part | combine_parts.py, place_part.py, refine_region.py | — | — | yes | 2026-11-25 |
| 2.6 colours | — | — | — | yes | 2026-11-25 |

## Common tools

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 0 Common tools | arrange_outputs.py, as_24gb.py, clay_views.py, cloud.py, cloud_worker.py, compare_in_blender.py, compare_models.sh, fix_comfy_kitchen.py, hardware.py, preview.py, render_preview.py, render_views.py, run_job.py | server_check.py | 42.0 GB | yes | 2026-11-25 |

## Front ends

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 5 Front ends | accounts.py, armed_character.py, auto_pipeline.py, data_sheet.py, flow.py, flow_page.py, hair_strands.py, inpaint_server.py, inpainting_assemble.py, inpainting_eyes.py, inpainting_page.py, inpainting_plan.py, inpainting_worker.py, nodes_core.py, page_place.py, pipeline_graph.py, run_flow.py, run_pipeline.py | — | — | yes | 2026-11-25 |

## Archive

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 99 Archive | cloth_sleeves.py, compare_hi3d.py, refine_face_tiles.py, regions.py, run_tests.py, try_settings.py, worn.py | — | 10.7 GB | yes | 2026-11-25 |
