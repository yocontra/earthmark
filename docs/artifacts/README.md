# Evaluation artifacts

Small, reviewable JSONs from strict frontier and pilot evaluations. Large run
directories, checkpoints, and terrain are gitignored. Acceptance values are
evidence, not claims: a failed gate means no release.

## Frontier acceptance

| Artifact | Run | Status |
|---|---|---|
| [omni/v21_acceptance.json](omni/v21_acceptance.json) | v21 | **Current.** Strict artifact, `passed: false`, 3/12 gates. |
| [omni/v20_acceptance.json](omni/v20_acceptance.json) | v20 | Superseded. Native 0.5 m + site-disjoint protocol, `passed: false`. |
| [omni/v13_acceptance.json](omni/v13_acceptance.json) | v13 | **Do not cite.** Invalid human fold 0: bootstrap tiles leaked into fold 0. |
| [omni/v6_acceptance.json](omni/v6_acceptance.json) | v6 | Historical. SAM-prompt falsification, `passed: false`, 4/12. |
| [omni/v5_acceptance.json](omni/v5_acceptance.json) | v5 | Superseded by v6, `passed: false`, 4/12. |
| [omni/v2_acceptance.json](omni/v2_acceptance.json) | v2 | Historical. Metrics superseded by v5 and v6. |

Run names are historical; see [frontier/README](../frontier/README.md) for the
current gate table and [frontier/HISTORY](../frontier/HISTORY.md) for the dated
campaigns.

## Pilot metrics

| Artifact | Contents | Caveat |
|---|---|---|
| [patch_unet_test_metrics.json](patch_unet_test_metrics.json) | Held-out fold-0 patch and U-Net metrics | Stored `fp_per_km2 = 17.44` uses a 9 km² denominator. The AOI stacks cover 34.66 km², so the corrected value is 4.53. The artifact is flagged, not rewritten. |

The metrics file is the historical pilot result. It is not a detection claim;
see [RESULTS](../RESULTS.md) and [LIMITATIONS](../LIMITATIONS.md).
