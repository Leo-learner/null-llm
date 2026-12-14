.PHONY: synth expand uni-blitz index export-edge build run eval eval-uni eval-llm fill-gaps

PYTHON ?= /opt/homebrew/bin/python3
PORT ?= 8765

synth:
	$(PYTHON) pipeline/synthesize.py --workers 4 --atoms-per-topic 8

uni-blitz:
	$(PYTHON) pipeline/university_blitz.py --workers 6 --atoms-per-topic 10 --max-expansion-rounds 20

expand:
	$(PYTHON) pipeline/synthesize.py --expand-domain "$(DOMAIN)" --expand-count 6 --workers 4

index:
	$(PYTHON) pipeline/build_index.py

export-edge:
	$(PYTHON) pipeline/export_edge.py

build:
	cd engine && cargo build --release

run:
	cd engine && ./target/release/nullllm-engine --index ../data/index --web ../web --gaps ../data/gaps.jsonl --port $(PORT)

eval:
	$(PYTHON) eval/benchmark.py --url http://127.0.0.1:$(PORT)

eval-uni:
	$(PYTHON) eval/benchmark_university.py --url http://127.0.0.1:$(PORT)

eval-llm:
	$(PYTHON) eval/benchmark.py --url http://127.0.0.1:$(PORT) --compare-llm

fill-gaps:
	$(PYTHON) pipeline/fill_gaps.py && $(PYTHON) pipeline/build_index.py
