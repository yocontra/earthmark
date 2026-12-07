# Third-party data and model terms

This file records terms relevant to the Omni frontier stack. It is not legal
advice; downstream redistributors must verify the current upstream terms.

## Data

| Dataset | Licence | Use |
|---|---|---|
| Chactún ML-ready lidar/masks, Figshare DOI `10.6084/m9.figshare.22202395` | CC BY 4.0 | training masks and visualisations |
| Historic England Aerial Investigation Mapping | Open Government Licence (OGL) | weak labels, retrieval |
| Environment Agency LiDAR Composite DTM | OGL | UK terrain backdrop |
| Ireland Sites and Monuments Record | CC BY 4.0 | weak points/zones; no exact masks |
| Geological Survey Ireland LiDAR DTM hillshade | CC BY 4.0 | 1 m public image-view tiles; weak training only |
| G-LiHT Yucatán East/West, OpenTopography DOI `10.5069/G9Z899N1`, `10.5069/G9TH8JX9` | CC BY 4.0 | unlabeled terrain and pseudo-labels |
| USGS 3DEP | public domain | unlabeled terrain |
| OpenStreetMap | ODbL | weak geography and hard negatives |
| Archaeoscape | **excluded** | custom non-commercial/no-localisation terms; not in training or released weights |

## Models and code

| Component | Upstream | Terms |
|---|---|---|
| Qwen3-VL | Alibaba Qwen | Apache-2.0 |
| V-JEPA 2 | Meta FAIR | MIT repository; check checkpoint terms |
| SAM (ViT-B) | Meta | Apache-2.0; check checkpoint terms |
| SAM 2.1 | Meta | upstream model licence; check redistribution |
| DINOv3 | Meta | upstream model licence; check checkpoint terms |
| Gemma | Google | Gemma Terms of Use |
| TypeSafe Jev API | TypeSafe | hosted API terms; optional teacher, no weight redistribution |
| ConvNeXt-T | timm / Meta | Apache-2.0-compatible model implementation |
| TerrainForge | this repository | generated data; no human labels |

TypeSafe Jev is used only as an optional teacher on public or synthetic
candidates. Micro-Jev is an independent model inspired by the typed/recurrent
interface; it does not contain TypeSafe weights and is not presented as Jev.
