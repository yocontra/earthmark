# Third-party data and model terms

This file records terms relevant to Earthmark v2. It is not legal advice;
downstream redistributors must verify the current upstream terms.

## Data

| Dataset | License | Use |
|---|---|---|
| USGS 3DEP / The National Map | public domain | unlabeled terrain and DEMs |
| USDA NAIP | public domain | aerial imagery |
| OpenStreetMap | ODbL | veto vectors and hard negatives |
| ADAF Ireland | Apache-2.0 | optional external transfer source (`exact_masks`); not bundled in this repo |
| Chactún Maya lidar/masks, Figshare DOI `10.6084/m9.figshare.22202395` | CC BY 4.0 | optional external transfer source (`exact_masks`); not bundled in this repo |
| Historic England Aerial Investigation Mapping | Open Government Licence v3.0 | optional external transfer source (`public_external_weak`); not bundled in this repo |

## Models and code

| Component | Upstream | Terms |
|---|---|---|
| Qwen2.5-VL | Alibaba Qwen | Apache-2.0 |
| ConvNeXt / ResNet backbones | timm | Apache-2.0 / BSD-3-Clause |
| PyTorch / torchvision | Meta | BSD-3-Clause |
| mlx-vlm | ml-explore | MIT |

Core Python dependencies are distributed under their respective upstream
licenses recorded in `pyproject.toml` and `uv.lock`.
