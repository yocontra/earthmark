<p align="center"><img src="docs/assets/earthmark-logo.png" alt="Earthmark — Open LiDAR Archaeology" width="820" /></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.15%2B-3776AB.svg" alt="Python 3.15+" />
  <img src="https://img.shields.io/badge/Apple%20Silicon-MPS%20%C2%B7%20MLX-black.svg" alt="Apple Silicon" />
  <img src="https://img.shields.io/badge/Airborne-LiDAR-4B9CD3.svg" alt="Airborne LiDAR" />
</p>

Earthmark is an open-source tool that scans airborne 3D laser maps (LiDAR) to find ancient ruins and earthworks hidden in satellite photos. It's built to work anywhere in the world with public LiDAR, starting with the American Southwest as Phase 1. It runs locally on Apple Silicon Macs and builds plain visual review sheets so people can check every lead.

<p align="center"><a href="FINDINGS.md">Findings Gallery</a> · <a href="WHITEPAPER.md">Whitepaper</a> · <a href="#invisible-in-satellite-photos-clear-in-lidar">Examples</a> · <a href="#how-it-works">How It Works</a> · <a href="#results">Results</a> · <a href="#quickstart">Quickstart</a> · <a href="#protecting-sensitive-sites">Ethics</a></p>

## Invisible in Satellite Photos, Clear in LiDAR

Each review sheet shows six views of the same spot: three ways of lighting the bare ground from 3D laser scans on top, plus an aerial photo, laser point density, and a height profile below.

> **See every result.** [`FINDINGS.md`](FINDINGS.md) has the full Phase 1 Arizona scan, map links, coordinates, and all 25 review sheets. [`WHITEPAPER.md`](WHITEPAPER.md) has the complete technical paper on the pipeline, tests, and results.

These first four examples come from the Phase 1 Arizona scan. The same bare-ground workflow applies to forest canopy, pasture, and desert scrub worldwide.

### Unmatched canyon-rim stone pueblo (Agua Fria)

![Six-view review sheet of a canyon-rim stone pueblo](docs/findings/plates/r016896_c001791__c000.png)

A grid of collapsed stone rooms about 25 m by 40 m on the canyon rim. In an aerial photo it looks like ordinary desert grass.

### Unmatched multi-room pueblo (Agua Fria)

![Six-view review sheet of a multi-room pueblo](docs/findings/plates/r016897_c001792__c000.png)

A tight cluster of stone rooms about 20 m across, with smaller mounds beside it. The aerial photo shows only scrub.

### Known site recovered blind (Pueblo La Plata)

![Six-view review sheet of Pueblo La Plata](docs/findings/plates/r016922_c001807__c000.png)

The model found Pueblo La Plata on its own, without being told where to look. Dozens of stone rooms rise more than 4 m above the mesa rim.

### Unmatched hilltop complex (Montezuma Castle area)

![Six-view review sheet of a hilltop complex](docs/findings/plates/r017075_c001886__c000.png)

Rooms are stacked across a terraced hilltop. The model spotted this from laser scans alone, with no aerial photo available, making it a priority for satellite and field checks.

## How It Works

```mermaid
flowchart LR
    A["Public LiDAR & Aerial Photos"] --> B["Strip Back Trees, Brush & Scrub"]
    B --> C["Spot Ruin-Like Shapes"]
    C --> D["Filter Modern Features"]
    D --> E["Local AI Second Look"]
    E --> F["Interactive Map & Sheets"]
```

- **Strip back trees, brush, and scrub:** laser pulses pass through vegetation, so the bare ground shows through.
- **Spot ruin-like shapes:** a vision model trained on terrain data, plus nearby aerial photos when they exist, flags suspicious bumps and outlines.
- **Filter modern features:** rule-based checks remove roads, power lines, farm rows, cliffs, and obvious natural drainage.
- **Local AI second look:** a small vision model reviews each candidate on your Mac and writes a short verdict.
- **Interactive map and sheets:** every lead becomes a six-view review sheet and a map you can open in a browser.

For the full pipeline, data bands, and thresholds, see [`WHITEPAPER.md`](WHITEPAPER.md).

## Results

### Phase 1: US Southwest

We test on 22 known Southwest ruins and 14 empty or modern areas the model has never seen.

| Version | Known ruins found | Precision | Notes |
| --- | ---: | ---: | --- |
| v1 | under 2% | 0.1% | Early pilot; far too noisy for field use |
| v2.0 | 10 of 22 (45.5%) | 58.8% | First usable version |
| Current v2 | 14 of 22 (63.6%) | 63.6% | Top 10 ranked hits are all real sites; 12 of 14 empty areas rejected |

On top of those tests, the Phase 1 Arizona scan covered 2,187 map tiles and about 110 km². It found 14 public ruins the model was not told about and turned up 441 new leads for experts to inspect. Two protected sites came up, and we withhold them. Full lists, coordinates, and map links live in [`FINDINGS.md`](FINDINGS.md). Run `earthmark build-report` to open an interactive dark-theme map and gallery in your browser.

### Where it's going next (Global Phase 2)

Earthmark's terrain pipeline and map filters aren't tied to Arizona. Any region with public airborne LiDAR can plug in with its own region config. Phase 2 extends the same workflow to global open LiDAR datasets, starting with Ireland, the Maya lowlands, and the UK, and anywhere else public laser scans exist. Nothing outside the US Southwest has been validated yet.

## Quickstart

You need macOS on Apple Silicon.

```bash
brew install pdal gdal
uv sync --extra vlm
```

Then scan and review what you found. `earthmark scan` is the general scanner for any configured LiDAR area, and `earthmark scan-az` is the Phase 1 Arizona preset.

```bash
earthmark scan --checkpoint <path> --out <dir>
earthmark scan-az --proposer-checkpoint <path> --out-dir <dir>
earthmark build-report --scan-dir <dir> --out <dir>
```

For training, evaluation, and release builds, run `earthmark --help` or read [`WHITEPAPER.md`](WHITEPAPER.md).

## Protecting Sensitive Sites

- **Protected sites stay private.** We never publish restricted or sensitive sites. Two came up in the Phase 1 Arizona scan, and we report only the count.
- **A lead is a guess until experts review it.** Every new candidate needs review by archaeologists, heritage offices, and local or indigenous authorities worldwide before anyone visits or announces it. Arizona examples are listed in [`FINDINGS.md`](FINDINGS.md).
- **Modern things can still fool the model.** Gravel quarries, rail yards, and farm rows look a lot like ruins from above. See three honest examples in [`FINDINGS.md`](FINDINGS.md).

## Documentation

- [`FINDINGS.md`](FINDINGS.md): Phase 1 Arizona scan results, all 25 review sheets, map links, and coordinates.
- [`WHITEPAPER.md`](WHITEPAPER.md): the full technical paper, including architecture, tests, and results.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
