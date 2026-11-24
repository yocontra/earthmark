.PHONY: setup coverage fetch terrain sites annotate labels patches chips eval train infer screen findings web release-check test

setup:
	uv sync
	uv run pytest -q

coverage:
	uv run lidar-arch coverage --region az --out data/regions/az_coverage.csv

fetch:
	uv run lidar-arch fetch --region az --aoi circlestone --kind dem

terrain:
	uv run lidar-arch terrain --region az --aoi circlestone --resolution 1

sites:
	uv run lidar-arch sites build --region az

labels:
	uv run lidar-arch labels validate --region az

patches:
	uv run lidar-arch patches build --region az --resolution 1 --size 112

chips:
	uv run lidar-arch chips build --region az --resolution 1 --size 512

eval:
	uv run lidar-arch eval compare --fold 0

train:
	uv run lidar-arch train --config configs/train_az.yaml

infer:
	uv run lidar-arch infer --aoi circlestone

screen:
	uv run lidar-arch screen --region az --stride-coarse 50 --stride-fine 5

findings:
	uv run lidar-arch findings verify --limit 200

web:
	uv run python web/build.py

test:
	uv run pytest -q

release-check:
	uv run lidar-arch release-check
