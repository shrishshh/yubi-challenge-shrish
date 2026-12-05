IMAGE ?= voiceguard:1.0.0

.PHONY: run build test local local-test sample clean

## One command: build the image and run everything end to end (~2 min).
run: build
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm $(IMAGE) python -m pytest

## Without Docker (needs Python 3.11+): exact same pinned deps in a venv.
local:
	python3 -m venv .venv && .venv/bin/pip install --no-deps -r requirements.lock
	PATH="$(CURDIR)/.venv/bin:$$PATH" PYTHONPATH=src sh scripts/run_all.sh

local-test:
	PYTHONPATH=src .venv/bin/python -m pytest

sample:
	PYTHONPATH=src python3 -m voiceguard sample --output data/sample_calls.jsonl --n 200

clean:
	rm -rf reports/*.jsonl reports/*.json reports/*.md artifacts .venv
