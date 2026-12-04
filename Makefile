.PHONY: setup codex-refine coverage fetch terrain sites annotate labels patches chips eval train infer screen findings web release-check test reference-freeze reference-verify reference-guard

codex-refine:
	uv run python scripts/refine_codex_multimodal.py all

setup:
	uv sync
	uv run python -m pytest -q

coverage:
	uv run earthmark coverage --region az --out data/regions/az_coverage.csv

fetch:
	uv run earthmark fetch --region az --aoi circlestone --kind dem

terrain:
	uv run earthmark terrain --region az --aoi circlestone --resolution 1

sites:
	uv run earthmark sites build --region az

labels:
	uv run earthmark labels validate --region az

patches:
	uv run earthmark patches build --region az --resolution 1 --size 112

chips:
	uv run earthmark chips build --region az --resolution 1 --size 512

eval:
	uv run earthmark eval compare --runs "baseline_random baseline_classical baseline_dino patch_unet_test"

train:
	uv run earthmark train --config configs/train_az.yaml

infer:
	uv run earthmark infer --aoi circlestone

screen:
	uv run earthmark screen --region az --stride-coarse 50 --stride-fine 5

findings:
	uv run earthmark findings verify --limit 200

web:
	uv run python web/build.py

test:
	uv run python -m pytest -q

release-check:
	uv run earthmark release-check

reference-freeze:
	uv run python scripts/freeze_reference_data.py

reference-verify:
	uv run python scripts/freeze_reference_data.py --verify

reference-guard:
	uv run python scripts/freeze_reference_data.py --guard-export "$(or $(DEST),data_hires/labels/reviewed_labels.gpkg)"
