.PHONY: setup lint fmt type check codex-refine hooks-install hooks-run hooks-update coverage fetch terrain sites annotate labels patches chips eval train infer screen findings web release-check test reference-freeze reference-verify reference-guard

codex-refine:
	uv run --extra frontier python scripts/refine_codex_multimodal.py all

setup:
	uv sync --all-extras
	uv run prek install --prepare-hooks
	uv run --extra frontier python -m pytest -q

lint:
	uv run --extra frontier ruff check .

fmt:
	uv run --extra frontier ruff format .

type:
	uv run --extra frontier ty check

hooks-install:
	uv run prek install --prepare-hooks

hooks-run:
	uv run prek run --all-files

hooks-update:
	uv run prek update

check: lint type
	uv run --extra frontier ruff format --check .
	@if grep -rnE '^[[:space:]]*lazy[[:space:]]+(import|from)[[:space:]]' --include='*.py' src tests scripts web; then \
		echo "error: Python 3.15 lazy imports are banned; keep imports eager"; exit 1; fi

coverage:
	uv run --extra frontier earthmark coverage --region az --out data/regions/az_coverage.csv

fetch:
	uv run --extra frontier earthmark fetch --region az --aoi circlestone --kind dem

terrain:
	uv run --extra frontier earthmark terrain --region az --aoi circlestone --resolution 1

sites:
	uv run --extra frontier earthmark sites build --region az

labels:
	uv run --extra frontier earthmark labels validate --region az

patches:
	uv run --extra frontier earthmark patches build --region az --resolution 1 --size 112

chips:
	uv run --extra frontier earthmark chips build --region az --resolution 1 --size 512

eval:
	uv run --extra frontier earthmark eval compare --runs "baseline_random baseline_classical baseline_dino patch_unet_test"

train:
	uv run --extra frontier earthmark train --config configs/train_az.yaml

infer:
	uv run --extra frontier earthmark infer --aoi circlestone

screen:
	uv run --extra frontier earthmark screen --region az --stride-coarse 50 --stride-fine 5

findings:
	uv run --extra frontier earthmark findings verify --limit 200

web:
	uv run --extra frontier python web/build.py

test:
	uv run --extra frontier python -m pytest -q

release-check:
	uv run --extra frontier earthmark release-check

reference-freeze:
	uv run --extra frontier python scripts/freeze_reference_data.py

reference-verify:
	uv run --extra frontier python scripts/freeze_reference_data.py --verify

reference-guard:
	uv run --extra frontier python scripts/freeze_reference_data.py --guard-export "$(or $(DEST),data_hires/labels/reviewed_labels.gpkg)"
