# Annotated bibliography

Every source in the README table is annotated here. Links were live at the time of writing; publisher bot walls may return 403 to automated checks. Each entry records what the source contributed and, where relevant, what it does not support.

## Primary comparators

**[Sakai et al. 2024, PNAS](https://doi.org/10.1073/pnas.2407652121)** is the closest prior work and the reason this pilot exists. It combines 10 cm RGB imagery, 112×112 crops, an ImageNet-pretrained CNN, and a 5 m probability map to screen 629 km² at Nazca, reducing 47,410 candidates to 1,309 high-potential candidates and 303 field-confirmed geoglyphs. Earthmark copies the label-efficient crop expansion (10 positives, 25 local negatives) but not the field confirmation, the sensor resolution, or the scale.

**[Sakai et al. 2024, PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11459208/)** supplied the operational details: crop size, positive/negative sampling, the 5 m probability map, the candidate counts, and the 1,200 screening / 1,440 field hours. The 47,410 → 1,309 step is about 36 candidates per high-potential candidate, the "36:1" figure used in comparisons; it is not a ratio of high-potential candidates to confirmed sites.

**[Guardian: 303 Nazca geoglyphs](https://www.theguardian.com/world/2024/sep/26/nazca-lines-peru-new-geoglyphs)** is a public-facing summary of the PNAS result. The coverage shows how easily "AI found 303 sites" loses the field-confirmation context, a framing Earthmark deliberately avoids.

**[ADAF](https://github.com/EarthObservation/adaf)** is an open archaeological feature detector for Irish lidar, with code and released weights. It demonstrated that barrows, ringforts, and enclosures can be detected on 0.5 m relief visualizations with modern object detectors. It was not run on Arizona here, so no transfer claim is made.

**[ADAF paper](https://doi.org/10.1016/j.jasrep.2026.105733)** describes the HRNet/Faster R-CNN pipeline and the roughly 10k labeled training features. The paper is a useful model for how to report a detector: classes, label counts, held-out evaluation, and released weights. Its 0.5 m inputs are a key difference from this pilot's 1 m DEM.

**[ADAF weights](https://github.com/EarthObservation/adaf/releases)** make ADAF a realistic future baseline. They also set an openness bar: a detector without weights is harder to audit. Earthmark's weights are local-only at the time of writing.

**[Q2000 Maya model](https://doi.org/10.7945/tbvg-8n31)** is an ArcGIS deep-learning package for 1 m lidar hillshade in the Maya lowlands. It shows that a packaged, usable detector can be built on the same terrain inputs Earthmark uses. It requires ArcGIS Pro and was not run here.

**[Q2000 evaluation](https://link.springer.com/article/10.1007/s10816-025-09741-5)** reports broadscale Maya detection with precision around 0.91 on held-out regions and external validation on G-LiHT. The gap between that precision and this pilot's 0.006 is a warning about landscape, labels, and task difficulty, not a like-for-like benchmark.

**[Sakai et al. 2023, JAS](https://doi.org/10.1016/j.jas.2023.105777)** is an earlier deep-learning Nazca detection study. It reinforced the small-crop lesson: local context around a feature is more learnable than whole-site classification. It also shows how quickly a detector's output distribution shifts when the landscape changes.

**[Broadscale Maya model, JAS 2024](https://www.sciencedirect.com/science/article/abs/pii/S0305440324000906)** covers multi-region generalization for Maya detection. The paper matters because Earthmark's Arizona-only training cannot support a national claim; cross-region evaluation is the missing evidence.

## Arizona and the US Southwest

**[LiDAR America, Instagram](https://www.instagram.com/lidar.america/)** provided feature-type inspiration and a stream of Arizona examples. The account shows what circular enclosures, rectangular compounds, and hilltop walls look like in lidar-derived relief. The account is not a survey source, and its images are not redistributed.

**[Circlestone post](https://www.instagram.com/p/DfkzugOnVS6/)** is the reference image for a circular stone enclosure and the seed for the Circlestone benchmark. It helped define the "what a ring looks like" target. The post's coordinate is a reference point, not a structure polygon.

**[Cane Spring Hilltop Ruins post](https://www.instagram.com/p/Df2N0lWleyq/)** is the reference for rectangular stone compounds on opposite sides of a rugged ridge. It seeded the rectangular-compound label and the Cane Spring benchmark. The pilot localized a candidate 11 m away but ranked it III, one of the run's most useful failures.

**[OpenTopography Perry Mesa, AZ](https://portal.opentopography.org/lidarDataset?opentopoID=OTLAS.012013.26912.1)** is the 2008 NCALM archaeology lidar collection over Perry Mesa, about 61 km². The collection is the reason Perry Mesa is a natural training area for Hohokam-era structures. This pilot used 3DEP DEMs rather than the raw NCALM point cloud, so the full resolution of that collection remains untapped.

**[USGS 3DEP summary for Arizona](https://pubs.usgs.gov/publication/fs20143085)** is a short state-level summary of 3DEP coverage and benefits. The summary explains why 1 m DEMs are available across Arizona and why a statewide screen is technically conceivable; conceivable is not the same as validated.

**[AGIC Arizona LiDAR Acquisition Plan](https://agic.az.gov/sites/default/files/2025-10/AZLidarAcquisitionPlan_Final_Dec2019.pdf)** is the state acquisition plan and the QL2-by-2023 context. The plan documents the patchwork of projects and quality levels that any statewide screen must handle, and explains why project selection and valid-fraction checks matter.

**[Picuris Pueblo drone lidar](https://experts.arizona.edu/en/publications/multi-sensor-drone-survey-of-ancestral-agricultural-landscapes-at/)** is a New Mexico example of multi-sensor drone survey for ancestral agricultural landscapes. The survey shows the value of sub-decimeter, site-scale data for features that 1 m regional DEMs cannot resolve. The example supports the argument for 0.5 m follow-up, not for the current model.

**[Hohokam irrigation reevaluation, KIVA 2025](https://www.tandfonline.com/doi/full/10.1080/00231940.2024.2446700)** is a recent reconsideration of Hohokam irrigation. The paper provides the canal and irrigation context for Arizona and warns that natural channels can mimic canals. Earthmark's `canal` class has one registry record and no dedicated training, so canal detection is not a result.

**[Hohokam irrigation, Human Ecology 2018](https://link.springer.com/article/10.1007/s10745-018-0023-x)** covers Middle Gila canal reconstruction. The reconstruction documents feature morphology and the scale mismatch: canals are long linear systems, while the pilot's 112 m crops see only a fragment. A linear-feature model would need a different sampling strategy.

**[Early Canal Systems, American Antiquity 2023](https://www.cambridge.org/core/journals/american-antiquity/article/early-canal-systems-in-the-north-american-southwest/D351FEDCAD5BA274B6365FF04068E104)** covers canal morphology and the natural-channel confusion problem. The paper directly informs the "alternative explanations" list in the verification notes and is a reminder that a candidate's type cannot be inferred from shape alone.

**[Chaco Roads Revisited, 2017](https://www.cambridge.org/core/journals/advances-in-archaeological-practice/article/remote-sensing-of-chaco-roads-revisited/95BBDE6BA4A222A2A18A771DD5F54927)** documents linear road features in the Southwest with lidar. The study is a model for how to present linear evidence with multiple renderings and cautious interpretation. Earthmark does not currently model roads, but they are a major false-positive source.

**[Grand Canyon topographic change, USGS 2009](https://pubs.usgs.gov/sir/2009/5116/sir2009-5116.pdf)** is a USGS study that includes archaeological-site lidar QA in the Grand Canyon. The study covers the practical issues: registration, vegetation, surface change, and the difference between a DEM and a site record. It informed the valid-fraction and multi-rendering checks.

**[Roosevelt Platform Mound Study](https://core.tdar.org/document/427114/archaeology-in-america-hohokam-platform-mounds)** supplies Hohokam platform-mound context from the Roosevelt area. The study gives the archaeological background for one of the target classes and a caution: platform mounds can be subtle, reshaped, and confused with natural rises.

**[Ceibal lidar, PLOS ONE 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0191619)** is lidar settlement archaeology in the Maya lowlands. The study is a clear example of lidar changing a settlement model at landscape scale. The work also shows the importance of ground verification and of publishing methods, not just detections.

**[Caracol lidar, PNAS 2011](https://www.pnas.org/doi/10.1073/pnas.1016538108)** is the foundational Maya lidar landscape study. It demonstrated that lidar can reveal intensive agriculture and settlement under canopy. Earthmark's 3DEP DEMs are bare-earth products, so the vegetation-penetration advantage is already partly spent before the model sees the terrain.

## Federal data and standards

**[USGS 3DEP](https://www.usgs.gov/3d-elevation-program)** is the national program that produces the 1 m DEMs used here. Its public-domain status is what makes an open pipeline possible. QL varies by project, which is why the manifest records the source project.

**[USGS 3DEP Lidar Point Clouds on AWS](https://registry.opendata.aws/usgs-lidar/)** documents the EPT/LAZ access model for 3DEP point clouds. That access model is the right path for 0.5 m products and for projects that are not in the DEM mosaic. The pilot used DEM COGs instead, which is faster but loses point-cloud control.

**[USGS Lidar Base Specification](https://www.usgs.gov/ngp-standards-and-specifications/3d-elevation-program-standards-and-specifications)** defines QL and classification. The specification is the reference for claims about QL1/QL2 and for why "1 m DEM" is not a single quality level. The pilot's QL claims come from project metadata, not from an independent point-cloud audit.

**[USGS 3DEP Spatial Metadata](https://www.usgs.gov/3d-elevation-program/3dep-spatial-metadata)** provides project footprints and QA metadata. The dataset is the source for selecting the right DEM where projects overlap. The Queen Valley case (two overlapping projects, one with nodata at the edge) is exactly why this matters.

**[OpenTopography 3DEP workflows](https://github.com/OpenTopography/OT_3DEP_Workflows)** provides programmatic access patterns for 3DEP. The patterns support reproducible downloads and avoid ad-hoc scraping. Earthmark's TNM client follows similar patterns but with its own retry and manifest logic.

**[USGS The National Map Orthoimagery](https://basemap.nationalmap.gov/)** is the public-domain satellite/orthoimagery service used for the verification panels. The service is the reason the packets can show a satellite comparison without a commercial tile license. Image dates vary, so a blank panel is not evidence of absence.

**[Sentinel-2](https://www.esa.int/Applications/Observing_the_Earth/Copernicus/Sentinel-2)** provides optional free satellite context. The product is coarser than the orthoimagery but has repeat coverage and spectral bands. Not used in the pilot; noted as a future corroboration source.

**[Copernicus land cover](https://www.esa-landcover-cci.org/)** provides a mask that could filter candidates by vegetation, water, and built-up areas. The pilot records landcover as null in the context JSON, so this is a planned improvement, not a result. Using it would help with the agricultural and modern false positives.

## Methods and machine learning

**[ResNet](https://doi.org/10.1109/CVPR.2016.90)** is the residual backbone used by the patch classifier. Its ImageNet weights are the reason the model can learn from a few hundred positive crops at all. The pilot used ResNet-18, not a larger variant, for speed on MPS.

**[ImageNet](https://doi.org/10.1109/CVPR.2009.5206848)** is the pretraining corpus behind the backbone. Pretraining is a label-efficiency trick, not a guarantee of transfer to terrain derivatives. The gap between patch validation and held-out detection is a transfer failure.

**[Shorten & Khoshgoftaar 2019](https://doi.org/10.1186/s40537-019-0197-0)** surveys augmentation for scarce labels. The pilot's flips, rotations, color jitter, noise, blur, and channel dropout follow this rationale. Augmentation cannot fix label placement errors.

**[U-Net](https://arxiv.org/abs/1505.04597)** is the segmentation architecture behind the context localizer. The design suits a heatmap, but the pilot's U-Net did not converge to useful localization (Dice 0.180). The architecture is not the bottleneck; the labels and the 1 m signal are.

**[EfficientNet](https://arxiv.org/abs/1905.11946)** is the U-Net encoder family. EfficientNet-B0 was chosen for MPS memory and speed. A larger encoder might improve fit, but it would not fix the weak targets.

**[DINOv2](https://arxiv.org/abs/2304.07193)** is the self-supervised backbone used for the few-shot baseline. After a chip-metadata fix, the fair DINOv2 run produced 58 scored candidates, 7 selected at 0.5, 7 false positives, and 0 true positives. That is a valid negative, not a success: the probe did not discriminate held-out labels.

**[Focal Loss](https://arxiv.org/abs/1708.02002)** is background on class imbalance. The pilot used BCE with `pos_weight=10` and Dice instead of focal loss. The false-positive rate suggests that imbalance handling alone is not enough.

**[segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)** is the U-Net implementation. The library made the EfficientNet-B0 encoder and standard augmentations available without custom code. The training loop, fold logic, and metrics are Earthmark's.

**[PAIRS](https://doi.org/10.1109/BigData.2015.7363884)** is a geospatial data-cube precedent. The paper informs the idea of tiled, windowed inference over large rasters. Earthmark's statewide path is a simplified version of that idea; it was not exercised.

**[Orengo et al. 2020, PNAS](https://www.pnas.org/doi/10.1073/pnas.2005583117)** covers automated mound detection with multisensor machine learning. The study is a strong example of combining terrain, imagery, and environmental priors. Earthmark uses only terrain, which limits the available signal.

**[Berganzo-Besga et al. 2021](https://discovery.ucl.ac.uk/id/eprint/10136958/1/Berganzoetal.2021.pdf)** describes hybrid MSRM plus deep learning for about 10k tumuli. The study shows the value of classical morphometry as a prior. The pilot's classical Hough baseline was much weaker, but it was a sanity check, not a tuned comparator.

**[ISPRS 2021 Maya point-cloud DL](https://isprs-annals.copernicus.org/articles/VIII-M-1-2021/133/2021/isprs-annals-VIII-M-1-2021-133-2021.pdf)** covers 3D point-cloud classification for archaeological sites. The paper points to a path beyond 2.5D DEM derivatives: use the point cloud directly. The pilot did not.

**[ADAF technical note, Remote Sensing 2025](https://www.mdpi.com/2072-4292/17/15/2733)** covers CNN object detection on lidar derivatives, with practical detail on tiling, labels, and evaluation. The note is a useful checklist for what a credible detector report should include. Earthmark's report is deliberately more negative because its results are worse.

**[JCAA 2021 cross-domain DL](https://journal.caa-international.org/articles/10.5334/jcaa.78)** reports Faster R-CNN/YOLO experiments for archaeology. The paper illustrates the domain-shift problem: a detector trained on one landscape and label convention rarely transfers unchanged. This is why the pilot does not claim cross-state accuracy.

**[Albrecht et al. 2019, IEEE Big Data](https://doi.org/10.1109/BigData47090.2019.9005548)** covers learning archaeological features from lidar. The paper is an early demonstration of the patch-classification approach and its limits. The pilot's 112 m crops and pretrained backbone follow the same family.

**[Davis et al. 2021, JAS](https://doi.org/10.1016/j.jas.2021.105433)** covers deep learning for Native American shell-ring detection. The paper is directly relevant to circular enclosure detection and to the importance of negative sampling. Shell rings are a different target from stone rings, so the result does not transfer automatically.

**[Argyrou & Agapiou 2022](https://doi.org/10.3390/rs14236000)** is a review of AI and remote sensing in archaeology. The review is a good map of the field and a source of caution about overclaiming. It reinforced the decision to publish failure cases and the field-confirmation gap.

**[Lidar, Space, and Time, 2023](https://www.annualreviews.org/content/journals/10.1146/annurev-anthro-041222-093758)** reviews what lidar has and has not delivered in archaeology. The review is particularly useful on the difference between landscape-scale discovery and site-scale interpretation. That view supports the README's refusal to call candidates discoveries.

## Lidar visualization and terrain analysis

**[Hesse 2010, Local Relief Models](https://doi.org/10.1002/arp.376)** describes the local relief model method used for the local relief band. Subtracting a Gaussian-smoothed DEM highlights microtopography while suppressing regional slope. The ±3 m clip is a pragmatic choice, not a universal one.

**[Zakšek et al. 2011, Sky-View Factor](https://doi.org/10.3390/rs3020398)** covers sky-view factor as a relief visualization. The method is often better than hillshade for faint features because it is less direction-dependent. Earthmark includes 5 m SVF in its terrain stack.

**[Doneus 2013, Openness](https://doi.org/10.3390/rs5126427)** covers openness as a relief visualization. Like SVF, it reduces the directional bias of hillshade. Earthmark writes positive openness and four hillshade azimuths (45°, 135°, 225°, 315°); multiple azimuths are a partial mitigation, not a substitute.

**[RVT](https://iaps.zrc-sazu.si/en/rvt)** is the Relief Visualization Toolbox. The toolbox packages LRM, SVF, openness, and other renderings and is the practical reference for Earthmark's relief derivatives.

**[PDAL](https://pdal.io/)** handles point-cloud processing. The code has a PDAL path for building 0.5 m DEMs from classified LAZ. The path was not used in the pilot, so no 0.5 m claim is made.

**[GDAL](https://gdal.org/)** covers raster I/O, warping, hillshade, slope, and COG handling. Most of the terrain pipeline is GDAL calls or rasterio equivalents. This is the unglamorous foundation of the project.

**[COG](https://www.cogeo.org/)** stands for cloud-optimized GeoTIFF. The 3DEP DEMs are COGs, which makes windowed reads and clipping practical. The pilot relies on this for AOI-scale work; a statewide run would need careful windowing.

## Site data, archives, and ethics

**[DINAA / Open Context (archived)](http://web.archive.org/web/20261110020404/https://opencontext.org/projects/416a274c-cf88-4471-3e31-93db825e9e4a)** is an open archaeological site-data model. The model shows how site records, provenance, and sensitivity can be represented without dumping coordinates. Earthmark's registry is much simpler and less rigorous. The live host was unreachable when this was written; the archived copy is linked.

**[DINAA, Antiquity 2018](https://www.cambridge.org/core/journals/antiquity/article/abs/digital-index-of-north-american-archaeology-networking-government-data-to-navigate-an-uncertain-future-for-the-past/F0A424CD30A456783BC18D08026B9939)** covers site-file aggregation and the sensitivity problem. The paper is a strong argument against publishing precise coordinates by default. The pilot now withholds all 16 candidates for exactly this reason.

**[AZSITE Access Policy](https://azsiteapp.rc.asu.edu/Azsite/links/Access%20Policy.pdf)** is Arizona's restricted site-data access policy. Earthmark did not access AZSITE and did not scrape it. Any licensed export must stay in `data/private/` and be handled under the policy.

**[ArizonaRuins.com](https://www.arizonaruins.com/)** is a public site typology that deliberately hides coordinates. The site is a useful model for public communication: describe the place, not the location. Site names alone can also be sensitive.

**[NPS Arizona archeological sites guide](https://img1.wsimg.com/blobby/go/47bce854-2f56-4764-81ab-e3776a674f28/downloads/ArizonaArcheologicalSites.pdf)** is a public list of Arizona archaeological sites. The list gives context and naming. It is not a coordinate source and should not be treated as a complete inventory.
