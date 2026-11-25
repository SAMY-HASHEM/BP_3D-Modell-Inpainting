# Pipeline structure

Built 2026-11-25T21:12:03 from the folders (commit 8ab7ac1 2026-11-25 Two processes: 1_model_generation and 2_inpainting (masking 2.1-2.7, then 2.8 encode, 2.9 inversion, ).

```mermaid
flowchart LR
  subgraph 1_model_generation["Model generation"]
    n1_0["1.0 pictures"]
    n1_1["1.1 views"]
    n1_2["1.2 cut out"]
    n1_3["1.3 de light"]
    n1_4["1.4 shape"]
    n1_5["1.5 detail"]
    n1_6["1.6 retopology"]
    n1_7["1.7 colours"]
    n1_8["1.8 surface detail"]
    n1_9["1.9 rig"]
  end
  subgraph 2_inpainting["Inpainting"]
    n2_1["2.1 views"]
    n2_2["2.2 put on"]
    n2_3["2.3 line up"]
    n2_4["2.4 marking"]
    n2_5["2.5 voxel mask"]
    n2_6["2.6 manual correction"]
    n2_7["2.7 mask file"]
    n2_8["2.8 encode"]
    n2_9["2.9 inversion"]
    n2_10["2.10 picture swap"]
    n2_11["2.11 protected mask"]
    n2_12["2.12 place part"]
    n2_13["2.13 colours"]
  end
  n1_0 --> n1_1
  n1_1 --> n1_2
  n1_2 --> n1_3
  n1_3 --> n1_4
  n1_4 --> n1_5
  n1_5 --> n1_6
  n1_6 --> n1_7
  n1_7 --> n1_8
  n1_8 --> n1_9
  n2_1 --> n2_2
  n2_2 --> n2_3
  n2_3 --> n2_4
  n2_4 --> n2_5
  n2_5 --> n2_6
  n2_6 --> n2_7
  n2_7 --> n2_8
  n2_8 --> n2_9
  n2_9 --> n2_10
  n2_10 --> n2_11
  n2_11 --> n2_12
  n2_12 --> n2_13
  n1_9 --> n2_1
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
| 2.1 views | views12.py | — | — | yes | 2026-11-25 |
| 2.2 put on | put_on.py | — | — | yes | 2026-11-25 |
| 2.3 line up | line_up.py | — | — | yes | 2026-11-25 |
| 2.4 marking | marking.py | — | — | yes | 2026-11-25 |
| 2.5 voxel mask | voxel_mask.py | — | — | yes | 2026-11-25 |
| 2.6 manual correction | cut_part.py, find_part.py | — | 1.8 GB | yes | 2026-11-25 |
| 2.7 mask file | mask_file.py | — | — | yes | 2026-11-25 |
| 2.8 encode | — | — | — | yes | 2026-11-25 |
| 2.9 inversion | inpaint.py, inversion.py | edit_judge.py, grid_judge.py, size_check.py | — | yes | 2026-11-25 |
| 2.10 picture swap | make_edit.py | edit_check.py, picture_check.py | — | yes | 2026-11-25 |
| 2.11 protected mask | — | — | — | yes | 2026-11-25 |
| 2.12 place part | combine_parts.py, place_part.py, refine_region.py | — | — | yes | 2026-11-25 |
| 2.13 colours | — | — | — | yes | 2026-11-25 |

## Common tools

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 0 Common tools | arrange_outputs.py, as_24gb.py, clay_views.py, cloud.py, cloud_worker.py, compare_in_blender.py, compare_models.sh, fix_comfy_kitchen.py, hardware.py, preview.py, render_preview.py, render_views.py, run_job.py | server_check.py | 42.0 GB | yes | 2026-11-25 |

## Front ends

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 5 Front ends | accounts.py, armed_character.py, auto_pipeline.py, data_sheet.py, flow.py, flow_page.py, hair_strands.py, inpaint_server.py, inpainting_assemble.py, inpainting_auto.py, inpainting_eyes.py, inpainting_page.py, inpainting_plan.py, inpainting_worker.py, nodes_core.py, page_place.py, pipeline_graph.py, run_flow.py, run_pipeline.py | — | — | yes | 2026-11-25 |

## Archive

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 99 Archive | cloth_sleeves.py, compare_hi3d.py, refine_face_tiles.py, regions.py, run_tests.py, try_settings.py, worn.py | — | 10.7 GB | yes | 2026-11-25 |
