.PHONY: run test

run:
	python -m src.run_all

test:
	pytest -v
