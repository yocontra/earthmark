# Third-party data and model terms

This file records terms relevant to Earthmark v2. It is not legal advice;
downstream redistributors must verify the current upstream terms.

## Data

| Dataset | Phase | License | Use |
|---|---|---|---|
| USGS 3DEP / The National Map | Phase 1 (US Southwest) | public domain | unlabeled terrain and DEMs |
| USDA NAIP | Phase 1 (US Southwest) | public domain | aerial imagery |
| OpenStreetMap | All regions | ODbL | veto vectors and hard negatives |
| ADAF Ireland | Phase 2 global transfer (optional, not bundled) | Apache-2.0 | external transfer source (`exact_masks`) |
| Chactún Maya lidar/masks, Figshare DOI `10.6084/m9.figshare.22202395` | Phase 2 global transfer (optional, not bundled) | CC BY 4.0 | external transfer source (`exact_masks`) |
| Historic England Aerial Investigation Mapping | Phase 2 global transfer (optional, not bundled) | Open Government Licence v3.0 | external transfer source (`public_external_weak`) |

## Models and code

| Component | Upstream | Terms |
|---|---|---|
| Qwen2.5-VL | Alibaba Qwen | Apache-2.0 |
| ConvNeXt / ResNet backbones | timm | Apache-2.0 / BSD-3-Clause |
| PyTorch / torchvision | Meta | BSD-3-Clause |
| mlx-vlm | ml-explore | MIT |

Core Python dependencies are distributed under their respective upstream
licenses recorded in `pyproject.toml` and `uv.lock`.
