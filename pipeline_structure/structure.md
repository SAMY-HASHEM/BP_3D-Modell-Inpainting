# Pipeline structure

Built 2026-12-07T15:20:51 from the folders and pipeline/scenario.json (commit 2196386 2026-12-07 Upload: rigging is a choice (Rig it, unticked), not automatic; a skeleton in the file is always kept).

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
  subgraph 2_inpaintingthe_request["2 Inpainting: the request"]
    2_1["2.1 edit request"]
    step_2_2["2.2a views<br/>2.2b put on<br/>2.2c picture swap<br/>2.2d line up<br/>2.2e marking"]
    prompt_judge{"Prompt judge"}
  end
  subgraph 3_masking["3 Masking"]
    3_0["3.0 brush"]
    3_1["3.1 points"]
    3_2["3.2 cubes"]
    3_3["3.3 six faces"]
    step_3_4["3.4a voxel mask<br/>3.4b manual correction<br/>3.4c protected mask"]
    3_5["3.5 mask judge"]
    3_6["3.6 mask file"]
    mask_good{"Good enough?"}
  end
  subgraph 2_inpaintingthe_change["2 Inpainting: the change"]
    step_2_3["2.3a encode<br/>2.3b inversion<br/>2.3c place part"]
    2_4["2.4 colours"]
    result_judge{"Like the expected photo?"}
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
  2_1 --> prompt_judge
  prompt_judge -. "not clear: ask the user" .-> 2_1
  prompt_judge -- "clear: n objects" --> step_2_2
  step_2_2 --> 3_0
  3_0 --> 3_1
  3_1 --> 3_2
  3_2 --> 3_3
  3_3 --> step_3_4
  step_3_4 --> 3_5
  3_5 --> mask_good
  mask_good -. "no: the cubes grow" .-> 3_2
  mask_good -- "yes: the mask" --> 3_6
  3_6 --> step_2_3
  step_2_3 --> result_judge
  result_judge -. "no: another seed" .-> step_2_3
  result_judge -- "yes" --> again
  again -. "yes: the next part" .-> 2_1
  again -- "no: finish" --> 2_4
  2_4 --> end
```

## Model generation

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 1.0 pictures | picture_from_prompt.py, picture_generation.py, picture_steps.py, picture_tools.py | — | 20.6 GB | yes | 2026-11-29 |
| 1.1 views | organise_pictures.py, sort_pictures.py, views_from_picture.py, views_from_video.py | — | — | yes | 2026-11-29 |
| 1.2 cut out | — | — | — | yes | 2026-11-25 |
| 1.3 de light | delight.py | — | — | yes | 2026-11-25 |
| 1.4 shape | compare_pixal3d.py, compare_pixal3d_mv.py, generate.py, multi_image.py, pick_seed.py | correct.py, judge.py, score_model.py | 45.7 GB | yes | 2026-11-29 |
| 1.5 detail | paint_front.py, swap_head.py | — | — | yes | 2026-11-25 |
| 1.6 retopology | fix_normals.py, retopo.py, skin_surface.py | — | 0.0 GB | yes | 2026-11-25 |
| 1.7 colours | albedo.py, describe_colours.py, merge_textures.py, paint_views.py, project_texture.py, texture_mesh.py, texture_mvadapter.py | — | 10.9 GB | yes | 2026-11-25 |
| 1.8 surface detail | detail_normals.py, picture_normals.py | — | 0.6 GB | yes | 2026-11-29 |
| 1.9 rig | fit_hands.py, hold_item.py, install_gemx.sh, motion_from_video.py, motion_to_rig.py, motion_track.py, render_video.py, rig.sh, rig_data.py, rig_from_glb.py, rig_head.py, rig_parts.py, rig_parts_picture.py, rig_picture.py, rig_views.py, transfer_rig.py, wave_demo.py | — | 0.2 GB | yes | 2026-11-26 |

## Inpainting

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 2.0 import | import_model.py | import_check.py | — | yes | 2026-11-29 |
| 2.1 edit request | edit_request.py | prompt_judge.py, request_check.py | — | yes | 2026-12-07 |
| 2.2a views | views12.py | — | — | yes | 2026-11-26 |
| 2.2b put on | put_on.py | — | — | yes | 2026-11-26 |
| 2.2c picture swap | expected_photo.py, make_edit.py | edit_check.py, photo_check.py, picture_check.py | — | yes | 2026-12-02 |
| 2.2d line up | line_up.py | — | — | yes | 2026-11-26 |
| 2.2e marking | marking.py | — | — | yes | 2026-11-26 |
| 2.3a encode | — | — | — | yes | 2026-11-26 |
| 2.3b inversion | inpaint.py, inversion.py, keep_outside.py | change_check.py, edit_judge.py, grid_judge.py, result_judge.py, size_check.py | — | yes | 2026-11-30 |
| 2.3c place part | combine_parts.py, place_part.py, refine_region.py | — | — | yes | 2026-11-29 |
| 2.4 colours | — | — | — | yes | 2026-11-26 |

## Masking

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 3.0 brush | brush.py | — | — | — | 2026-12-07 |
| 3.1 points | centre_point.py | centre_check.py | — | yes | 2026-12-07 |
| 3.2 cubes | cube_area.py | cube_check.py | — | yes | 2026-11-26 |
| 3.3 six faces | face_pairs.py, six_faces.py | — | — | yes | 2026-12-07 |
| 3.4a voxel mask | voxel_mask.py | — | — | yes | 2026-11-30 |
| 3.4b manual correction | cut_part.py, find_part.py | — | 1.7 GB | yes | 2026-11-29 |
| 3.4c protected mask | — | — | — | yes | 2026-11-26 |
| 3.5 mask judge | — | mask_judge.py | — | yes | 2026-12-02 |
| 3.6 mask file | mask_file.py | — | — | yes | 2026-11-26 |

## Common tools

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 0 Common tools | arrange_outputs.py, as_24gb.py, clay_views.py, cloud.py, cloud_worker.py, compare_in_blender.py, compare_models.sh, fix_comfy_kitchen.py, hardware.py, preview.py, render_preview.py, render_views.py, run_job.py, vision_service.py | server_check.py | 97.6 GB | yes | 2026-11-29 |

## Front ends

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 5 Front ends | accounts.py, armed_character.py, auto_pipeline.py, data_sheet.py, flow.py, flow_page.py, hair_strands.py, inpaint_server.py, inpainting_assemble.py, inpainting_eyes.py, inpainting_page.py, inpainting_plan.py, inpainting_worker.py, nodes_core.py, page_place.py, pipeline_graph.py, run_flow.py, run_pipeline.py | — | — | yes | 2026-12-07 |

## Archive

| Node | Scripts | Judges | Models | Documentation | Changed |
|---|---|---|---|---|---|
| 99 Archive | cloth_sleeves.py, compare_hi3d.py, refine_face_tiles.py, regions.py, run_tests.py, try_settings.py, worn.py | — | 10.7 GB | yes | 2026-11-25 |
