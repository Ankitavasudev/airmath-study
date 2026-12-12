.PHONY: data run curves figures report repro test

data:
	python scripts/fetch_mnist.py

run:
	python -m bench.run --full

curves:
	python -m bench.curves

figures:
	python -m bench.plots

report:
	python -m bench.summarize
	python -m bench.report

repro: run curves figures report

test:
	python -m pytest -q
