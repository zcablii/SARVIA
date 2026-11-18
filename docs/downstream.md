# Downstream benchmarks

Each dataset has a `base` and a `large` recipe under `downstream/configs/`.
The model argument selects SARVIA-ViT-B or SARVIA-ViT-L. The configurations
specify all image transforms, optimizer groups, anchor settings, losses and
training schedules. Training starts from the exported visual core and learns
the spatial adapter and task head together with the backbone.

| Task argument | Dataset | Model head | Schedule | Global batch |
|---|---|---|---:|---:|
| `airpol` | AIR-PolSAR-Seg-2 | UPerNet + auxiliary FCN | 40,000 steps | 16 |
| `whu` | WHU-OPT-SAR | UPerNet + auxiliary FCN | 40,000 steps | 16 |
| `earthmap` | OpenEarthMap-SAR | UPerNet + auxiliary FCN | 40,000 steps | 16 |
| `rsar` | RSAR | Oriented R-CNN + SimpleFPN | 12 epochs | 8 |
| `sardet` | SARDet-100K | Cascade R-CNN | 12 epochs | 8 |
| `m4sar` | M4-SAR | Oriented R-CNN | 12 epochs | 8 |

The GPU count must divide the global batch. The launcher adjusts the per-device
batch; it does not change the learning rate, schedule or image size.

## Data directories

Obtain the benchmark data from the original providers:
[AIR-PolSAR-Seg-2.0](https://www.radars.ac.cn/web/data/getData?dataType=SARDataset_en&pageType=en),
[WHU-OPT-SAR](https://github.com/AmberHen/WHU-OPT-SAR-dataset),
[OpenEarthMap-SAR](https://zenodo.org/records/14622048),
[RSAR](https://github.com/zhasion/RSAR),
[SARDet-100K](https://github.com/zcablii/SARDet_100K), and
[M4-SAR](https://github.com/wchao0601/M4-SAR).
Follow each provider's usage and attribution terms. Benchmark images and
annotations are not included in the model bundle.

Pass the indicated root with `--data-root`. Prepared annotation manifests are
cached under `data/prepared/<task>/`; they are generated locally and are not
part of the source release.

```text
RSAR/
  train/{images,annfiles}/
  test/{images,annfiles}/

SARDet_100K/
  JPEGImages/{train,val,test}/
  Annotations/{train,val}.json
  test.json

M4-SAR/sar/
  images/{train,val,test}/*.jpg
  labels/{train,val,test}/*.txt

AIR-PolSAR-Seg-2/
  {train,val}/{hh,hv,vv,gt}/*.tiff

WHU-OPT-SAR/
  sar/*.tif
  lbl/*.tif

OpenEarthMap-SAR/
  {train,val,test}/sar_images/*.tif
  {train,val,test}/labels/*.tif
```

- **RSAR:** DOTA-style quadrilateral annotations; mixed JPG, PNG and BMP image
  filenames are resolved by stem. Six classes: ship, aircraft, car, tank, bridge,
  harbor.
- **SARDet:** official COCO annotations and the six-class ordering supplied in
  the dataset. The original image IDs and box coordinates are preserved.
- **M4-SAR:** each label row contains a class ID followed by four normalized
  `(x,y)` corners. Class order is bridge, harbor, oil tank, playground, airport,
  wind turbine. Coordinates outside image bounds are retained.
- **AIR-PolSAR:** the three input channels are HH, HV and VV amplitude images.
  Ground-truth IDs are the six native semantic classes.
- **WHU:** scenes are sorted and shuffled with seed 42 into 60/20/20 train,
  validation and test scenes. Complete 256-pixel tiles are used; incomplete edge
  tiles are discarded. Label values 10–70 map to classes 0–6; zero is ignored.
- **EarthMap:** all 4,333 official pseudo-labeled training images are used.
  The official validation and test sets contain 210 and 490 images. Label IDs
  1–8 map to classes 0–7; IDs 0 and 255 are ignored.

The recipes normalize three-channel inputs with mean and standard deviation
127.5 in the 8-bit display scale. They retain dataset-specific spatial
augmentation and class mappings. Preserve the original benchmark files when
preparing the cached manifests.

## Training and evaluation protocol

The final scheduled checkpoint is the reported model. Test data is monitored
during training for datasets with a test split; AIR uses its official validation
split. Monitoring does not choose a best checkpoint. At training completion,
metrics from validation of the final checkpoint are reused, avoiding a duplicate
evaluation pass. These monitored test sets should not be described as an
unseen model-selection set.

Segmentation reports native MMSegmentation metrics. SARDet reports COCO bounding
box AP. RSAR uses the native rotated-box mAP evaluation. M4-SAR reports rotated
AP at IoU 0.50 and 0.75, with `mAP` equal to AP50.

For M4-SAR, final rotated-box NMS uses IoU 0.5 for SARVIA-ViT-B and 0.1
for SARVIA-ViT-L. Both use a score threshold of 0.05 and at most 2,000
detections per image. These are inference settings; evaluation still reports
AP at IoU 0.50 and 0.75.

The `SARVIA-Benchmarks` bundle stores a tensor-only final checkpoint,
`config.json`, `metrics.json`, `metrics.jsonl` and `train.log` for each released
dataset/model pair. Numerical log records retain their recorded iteration and
epoch values. Nonfinite diagnostic scalars, if present in a framework log, are
represented by explicit strings rather than invalid JSON numbers. The final
published weight tensors are checked for finiteness.

The provided checkpoints support evaluation without repeating pretraining.
Retraining may differ across random seeds, hardware, attention kernels and
distributed process counts. A short smoke verifies execution and loading; it
does not establish the final benchmark score.
