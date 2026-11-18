# Pretraining data

`SARVIA-Pretrain` is a self-contained, indexed corpus with lossless raw SAR
arrays, SAR displays, source metadata and task eligibility indexes. SARLO's
optical imagery is stored in a separate companion so that its access terms can
be handled independently.

| Source | Released samples | Training | Validation | Reserved |
|---|---:|---:|---:|---:|
| TerraMesh | 10,000 | 9,600 | 400 | 0 |
| KuroSiwo | 10,000 | 9,600 | 400 | 0 |
| SARLO | 119,251 | 101,699 | 8,700 | 8,852 |

The fixed validation question panel uses **20 questions per active task variant**,
balanced across applicable sources. Validation image counts are not question
counts. Reserved samples are not used by the loss-based training sampler.

The subset is selected with seed 3407. All active source/task combinations have
eligible anchors after selection. TerraMesh retains complete four-observation
scene groups; KuroSiwo retains the native multi-time/polarization arrays inside
each sample. Image-level checks and the established geographic split are applied
before subsetting.

## Stored information

- Lossless raw SAR arrays with their stored precision and measurement domain.
- Official 8-bit SARLO SAR PNGs at native resolution, plus the corresponding
  448-pixel model display. Native 256/512/1024 windows share the same crop across
  SAR, optical and raw statistics.
- Sensor/product identity, polarization, acquisition time information, available
  geography, native pixel spacing and source/member checksums.
- Dataset-specific validity evidence and explicit validity or registration
  assumptions. An assumption is never represented as a measured acquisition
  mask or a measured registration error.
- Deterministic task definitions and indexes. Training does not rescan the
  original archives or read source text annotations.

Human captions, semantic labels and model-generated semantic pseudo-labels are
not used to construct pretraining answers. Answers come from known image
transforms, source identities or numerical raw-data computations.

## Validity and geometry

TerraMesh and KuroSiwo samples satisfy their dataset-specific full-validity
checks. For SARLO, source/member checksums, corruption checks and finite raw
values are required. Where native acquisition masks are unavailable, validity
is assumed from the pinned official release and recorded as such.

SARLO tasks use an assumed common grid for the official paired images. Measured
registration error is unknown. Fine localization and synthetic-shift targets
describe operations on that common grid; they do not constitute a sensor
registration measurement.

Known held-out test coverage and the configured spatial error buffer were
excluded before release. Samples without sufficient geographic metadata were
retained with unknown overlap status. Complete geographic isolation is therefore
not claimed.

## Optical access

The optical companion is included in [GreatBird/SARVIA](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main/SARVIA-Optical)
with public redistribution authorization confirmed by the project maintainers.
The original optical provider's terms still apply, as described in the
[SARLO dataset card](https://huggingface.co/datasets/ONERA/SARLO-80/blob/main/README.md);
the imagery is not relicensed under the code's Apache-2.0 license.

Download the prepared companion from the code repository root:

```bash
hf download GreatBird/SARVIA --repo-type dataset \
  --include "SARVIA-Optical/*" --local-dir huggingface
```

The following alternative workflows reconstruct the same companion from an
authorized source copy.

If you already have an authorized copy of the pinned official archives:

```bash
python -m adaptation.optical \
  --data huggingface/SARVIA-Pretrain \
  --official-root /path/to/official/SARLO \
  --output /path/to/optical-companion
```

The same utility can retrieve the pinned archives from the provider when that
revision is available:

```bash
python -m adaptation.optical \
  --data huggingface/SARVIA-Pretrain \
  --download --output /path/to/optical-companion
```

This may download the complete original archives into the Hugging Face cache.
The utility verifies the exact optical source-member hash and rebuilds the
native/model views. It rejects a different optical image instead of silently
assigning it the existing pair's geometry evidence.

The provider also documents reconstruction from optical source metadata and
SICD geometry. See its
[reconstruction instructions](https://huggingface.co/datasets/ONERA/SARLO-80/blob/main/README_OPTICAL_RECONSTRUCTION.md).
Availability of SICD metadata and provider access rights must be established
for this route. Reconstructed or updated imagery can differ from the pinned
pixels; it requires new validity/geometry evidence and task preparation.

## Attribution and licenses

- **TerraMesh:** Blumenstiel et al., *TerraMesh: A Planetary Mosaic of Multimodal
  Earth Observation Data*. [Official dataset](https://huggingface.co/datasets/ibm-esa-geospatial/TerraMesh).
  CC-BY-SA-4.0. Contains modified Copernicus Sentinel data.
- **KuroSiwo:** Bountos et al., *Kuro Siwo: 33 billion m² under the water. A global
  multi-temporal satellite dataset for rapid flood mapping*.
  [Official project](https://github.com/Orion-AI-Lab/KuroSiwo).
  The authors declare CC BY for the dataset. Contains modified Copernicus
  Sentinel-1 data; consult the original provider's applicable license.
- **SARLO:** Debuysère et al., *SARLO-80: Worldwide Slant SAR Language Optic
  Dataset 80cm*. [Official dataset](https://huggingface.co/datasets/ONERA/SARLO-80).
  The current dataset card declares CC-BY-SA-4.0. SAR imagery originates from
  the Umbra Open Data Program; attribution to Umbra is retained. Optical
  imagery remains subject to its provider's separate terms.

The public subset and deterministic preprocessing are modifications of these
sources. Source-specific licenses apply; the code's Apache-2.0 license does
not replace them.
