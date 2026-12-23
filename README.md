<p align="center"><img src="docs/assets/earthmark-logo.png" alt="Earthmark — Open LiDAR Archaeology" width="820" /></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.15%2B-3776AB.svg" alt="Python 3.15+" />
  <img src="https://img.shields.io/badge/Apple%20Silicon-MPS%20%C2%B7%20MLX-black.svg" alt="Apple Silicon" />
  <img src="https://img.shields.io/badge/USGS%203DEP-LiDAR-4B9CD3.svg" alt="USGS 3DEP LiDAR" />
</p>

Earthmark scans public 3D laser maps (LiDAR) of the American Southwest to find ancient ruins and earthworks that blend into the ground in satellite photos. It runs locally on Apple Silicon Macs and builds simple visual review sheets so humans can check every single lead.

<p align="center">
  <a href="FINDINGS.md">Findings Gallery</a> ·
  <a href="WHITEPAPER.md">Whitepaper</a> ·
  <a href="#invisible-in-satellite-photos-clear-in-lidar">Examples</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#results">Results</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#protecting-sensitive-sites">Ethics</a>
</p>

## Invisible in Satellite Photos, Clear in LiDAR

Each review sheet compares six views of the same spot: three ways of lighting the bare ground from 3D laser scans on top, and a normal aerial photo, laser point density, and height profile on the bottom.

> **See every result.** [`FINDINGS.md`](FINDINGS.md) has the full Arizona scan, map links, coordinates, and all 25 review sheets. [`WHITEPAPER.md`](WHITEPAPER.md) holds the complete arXiv-ready paper with the architecture, ablations, and benchmarks.

### Unmatched canyon-rim stone pueblo (Agua Fria)

![Six-view review sheet of a canyon-rim stone pueblo](docs/findings/plates/r016896_c001791__c000.png)

A grid of collapsed stone rooms about 25 m by 40 m, sitting right on the canyon rim. In the aerial photo it looks like ordinary desert grass.

### Unmatched multi-room pueblo (Agua Fria)

![Six-view review sheet of a multi-room pueblo](docs/findings/plates/r016897_c001792__c000.png)

A tight cluster of stone rooms about 20 m across, with smaller mounds beside it. The aerial photo shows nothing but scrub.

### Known site recovered blind (Pueblo La Plata)

![Six-view review sheet of Pueblo La Plata](docs/findings/plates/r016922_c001807__c000.png)

Our model found Pueblo La Plata on its own, without being told where to look. Dozens of stone rooms rise more than 4 m above the mesa rim.

### Unmatched hilltop complex (Montezuma Castle area)

![Six-view review sheet of a hilltop complex](docs/findings/plates/r017075_c001886__c000.png)

Rooms are stacked across a terraced hilltop. The model spotted it from laser scans alone, with no aerial photo available, so it's high priority for a satellite and field check.

## How It Works

```mermaid
flowchart LR
    A["Public LiDAR & Photos"] --> B["Strip Back Vegetation"]
    B --> C["Spot Ruin-Like Shapes"]
    C --> D["Filter Modern Features"]
    D --> E["Local AI Second Look"]
    E --> F["Interactive Map & Sheets"]
```

- **Strip back vegetation:** laser pulses pass through desert scrub, so we can see the bare ground underneath.
- **Spot ruin-like shapes:** a vision model trained on terrain data (and nearby aerial photos when they exist) flags suspicious bumps and outlines.
- **Filter modern features:** rule-based checks weed out roads, power lines, farmland rows, cliffs, and obvious natural drainage.
- **Local AI second look:** a small vision model reviews each candidate on your Mac and writes a short verdict.
- **Interactive map and sheets:** every lead becomes a six-view review sheet, plus a map you can open in the browser.

Curious about the details? [`WHITEPAPER.md`](WHITEPAPER.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) cover the full pipeline, data bands, and thresholds.

## Results

We test on 22 known Southwest ruins and 14 empty or modern areas the model hasn't seen.

| Version | Known ruins found | Precision | Notes |
| --- | ---: | ---: | --- |
| v1 | under 2% | 0.1% | Early pilot; far too noisy for field use |
| v2.0 | 10 of 22 (45.5%) | 58.8% | First usable version |
| Current v2 | 14 of 22 (63.6%) | 63.6% | Top 10 ranked hits are all real sites; 12 of 14 empty areas rejected |

The 9-region Arizona scan covered 2,187 map tiles and about 110 km². It found 14 public ruins the model wasn't told about, and turned up 441 new leads for experts to inspect. Two protected sites came up, and we withhold them. Full lists, coordinates, and map links live in [`FINDINGS.md`](FINDINGS.md). Run `earthmark build-report` and it opens an interactive dark-theme map and gallery in your browser.

## Quickstart

You'll need macOS on Apple Silicon.

```bash
brew install pdal gdal
uv sync --extra vlm
```

Then scan and look at what you found:

```bash
earthmark scan --checkpoint <path> --out <dir>
earthmark scan-az --proposer-checkpoint <path> --out-dir <dir>
earthmark build-report --scan-dir <dir> --out <dir>
```

Don't have a trained model yet? [`docs/TRAINING.md`](docs/TRAINING.md) covers training your own, running the evaluation, and building a release bundle.

## Protecting Sensitive Sites

- **Protected sites stay private.** We never publish restricted or sensitive sites. Two came up in the Arizona scan, and we report only the count.
- **A lead is a guess until experts review it.** Every new candidate needs review by archaeologists and state and tribal heritage offices before anyone visits or announces it.
- **Modern things can still fool the model.** Gravel quarries, rail yards, and farm rows look a lot like ruins from above. See three honest examples in [`FINDINGS.md`](FINDINGS.md).

## Documentation

- [`FINDINGS.md`](FINDINGS.md): Arizona scan results, all 25 review sheets, map links, and coordinates.
- [`WHITEPAPER.md`](WHITEPAPER.md): the full arXiv-ready paper, including architecture, ablations, and benchmarks.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): how the pipeline works, down to the data bands and thresholds.
- [`docs/TRAINING.md`](docs/TRAINING.md): training on Apple Silicon, evaluation, and release bundles.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
