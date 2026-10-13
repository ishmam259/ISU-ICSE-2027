"""Synthetic-to-real translation for ISU-Challenge Track A (team IUT_event_horizon).

Modules:
    data          dataset download and image loaders
    camera_model  Stage 0: camera model fitted on the synthetic/real pairs
    segmentation  class masks from the instance_seg PNGs, control maps, protection masks
    attacks       appearance-only edits that induce VLM failures
    pipeline1     ControlNet img2img translator (pretrained models, no training)
    make_submission  command-line builder for official-layout submissions
"""
