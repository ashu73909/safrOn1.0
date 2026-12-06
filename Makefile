.PHONY: install run test test-cov docker-build docker-up docker-down docker-logs clean lint

# --- Local (non-Docker) workflow ---

install:
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
	@echo ""
	@echo "Done. Activate with: source .venv/bin/activate"
	@echo "Then add a GGUF model to models/ (see models/README.md) before running."

run:
	uvicorn app.main:app --reload --host "$${SAFRON_HOST:-$${LUMINIX_HOST:-0.0.0.0}}" --port "$${SAFRON_PORT:-$${LUMINIX_PORT:-8000}}"

test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=app --cov-report=term-missing

# --- Docker workflow ---

docker-build:
	docker compose build

docker-up:
	docker compose up -d --wait
	docker compose ps safron

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

# --- Housekeeping ---

clean:
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true

lint:
	python -m py_compile $$(find app -name "*.py")
	@echo "Syntax check passed."
