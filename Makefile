PYTHON ?= python3
COMPOSE = docker compose

.PHONY: help env up health seed index model-pull model-status restart down clean test

help:
	@echo "Setup: make env up seed model-pull index health"
	@echo "Client: docker compose exec agent python -m src.cli --help"
	@echo "Checks: make test; observability: src.cli trace REQUEST_ID / metrics"

env:
	$(PYTHON) -m src.cli env

up: env
	$(COMPOSE) --profile model up --build -d --wait --wait-timeout 180

health:
	$(COMPOSE) exec -T agent python -m src.cli health

seed:
	$(COMPOSE) exec -T agent python -m src.cli seed

index:
	$(COMPOSE) exec -T agent python -m src.cli index

model-pull:
	$(COMPOSE) exec -T agent python -m src.cli model-pull

model-status:
	$(COMPOSE) exec -T ollama ollama ps

restart:
	$(COMPOSE) stop agent domain
	$(COMPOSE) restart db
	$(COMPOSE) up -d --wait --wait-timeout 180 db domain agent

down:
	$(COMPOSE) --profile model down

clean:
	$(COMPOSE) --profile model down --volumes

test: env
	uv run --locked pytest

