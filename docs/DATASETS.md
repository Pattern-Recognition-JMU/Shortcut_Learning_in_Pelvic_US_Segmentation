# PFUS1 data access and layout

This benchmark uses the PFUS1 dataset described by Solís-Martín et al., *PFUS1: premier pelvic floor ultrasound segmentation dataset: a resource for advancing research*. Obtain the source frames and polygon annotations from the dataset provider and follow its terms of use. This repository does not distribute ultrasound images or segmentation masks.

Set `PFUS1_SOURCE` to the directory containing one subdirectory per patient. Each PNG frame must have a matching JSON annotation file with the same filename stem:

```text
PFUS1_SOURCE/
  P000/
    frame_000.png
    frame_000.json
    ...
  ...
```

The JSON annotation files contain polygon objects with `label` and `pol` fields. The [data generation scripts](../data_generation/) use these annotations to create segmentation masks and organize the benchmark datasets into nnU-Net-style folders (`imagesTr`, `labelsTr`, `imagesTs`, and `labelsTs`, as applicable).

The case lists and caliper plan contain PFUS1 case identifiers and, for the caliper plan, image coordinates. They contain no patient names or source image pixels. Follow the PFUS1 terms of use when using or redistributing these dataset-derived files.
