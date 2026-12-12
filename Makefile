.PHONY: data run ablate curves figures report repro test

data:
	python scripts/fetch_mnist.py

run:
	python -m bench.run --full

ablate:
	python -m bench.ablate

curves:
	python -m bench.curves

figures:
	python -m bench.plots

report:
	python -m bench.summarize
	python -m bench.report

repro: run ablate curves figures report

test:
	python -m pytest -q
