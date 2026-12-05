.PHONY: help install build validate train predict drift performance evidencias serve test test-stdlib lint fmt clean docker-build docker-up docker-train docker-drift docker-down

PY ?= python
COMPOSE ?= docker compose

help:
	@echo "Targets disponibles:"
	@echo "  install       Instala el paquete en modo editable con extras de desarrollo"
	@echo "  build         Construye el dataset procesado (ingesta -> limpieza -> features)"
	@echo "  validate      Corre las reglas de calidad sobre los datos crudos"
	@echo "  train         Entrena, evalua y registra el modelo"
	@echo "  predict       Genera pronosticos con el modelo 'latest'"
	@echo "  drift         Compara los meses recientes contra el entrenamiento"
	@echo "  performance   Contrasta pronosticos guardados contra el conteo real"
	@echo "  evidencias    Copia los reportes a docs/evidencias para versionarlos"
	@echo "  serve         Levanta la API localmente (sin Docker)"
	@echo "  test          Corre las pruebas con pytest"
	@echo "  test-stdlib   Corre las pruebas solo con la biblioteca estandar"
	@echo "  lint          Revisa estilo con ruff"
	@echo "  fmt           Formatea con ruff"
	@echo "  clean         Borra artefactos generados"
	@echo "  docker-build  Construye la imagen Docker"
	@echo "  docker-up     Levanta el servicio de inferencia con compose"
	@echo "  docker-train  Ejecuta el pipeline completo dentro de Docker"
	@echo "  docker-drift  Ejecuta el monitoreo de deriva dentro de Docker"
	@echo "  docker-down   Detiene los servicios"

install:
	$(PY) -m pip install -e ".[all]"

build:
	$(PY) -m divorcios.dataset build

validate:
	$(PY) -m divorcios.validate

train:
	$(PY) -m divorcios.train

predict:
	$(PY) -m divorcios.predict

drift:
	$(PY) -m divorcios.drift

performance:
	$(PY) -m divorcios.performance

# Copia los reportes de artifacts/reports a docs/evidencias, para que las
# evidencias queden versionadas y se puedan revisar sin ejecutar el pipeline.
evidencias:
	mkdir -p docs/evidencias
	cp artifacts/reports/validation.json docs/evidencias/
	cp artifacts/reports/metrics.md docs/evidencias/
	cp artifacts/reports/metrics.json docs/evidencias/
	cp artifacts/reports/drift.json docs/evidencias/
	cp artifacts/reports/performance.json docs/evidencias/
	cp artifacts/reports/coeficientes.csv docs/evidencias/
	cp artifacts/reports/pronostico_siguiente_mes.csv docs/evidencias/

serve:
	$(PY) -m divorcios.api

test:
	$(PY) -m pytest -q

test-stdlib:
	$(PY) -m unittest discover -s tests -t tests

lint:
	$(PY) -m ruff check src tests

fmt:
	$(PY) -m ruff format src tests

clean:
	rm -rf artifacts .pytest_cache .ruff_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +

docker-build:
	GIT_COMMIT=$$(git rev-parse HEAD) $(COMPOSE) build

docker-up:
	$(COMPOSE) up -d api

docker-train:
	$(COMPOSE) run --rm trainer

docker-drift:
	$(COMPOSE) run --rm monitor

docker-down:
	$(COMPOSE) down
