# Developer entry points. CI runs `install`, `check`, then the commit-stage hooks.
# Match the virtual environment used by the Git hooks and CI.
override BIN := .venv/bin
PYTHON_VERSION := 3.15.2
WHEEL_OUT_DIR ?= dist

.PHONY: bootstrap install ui-install ui-build ui-check wheel wheel-smoke hooks hooks-check fmt check check-python

bootstrap: hooks           ## one-time setup in a clone

install: ui-install ui-build  ## create the virtual environment, install dependencies, and build the web UI
	uv sync --locked --inexact --python $(or $(UV_PYTHON),$(PYTHON_VERSION))

ui-install:                ## install web dashboard dependencies from web/pnpm-lock.yaml
	pnpm --dir web install --frozen-lockfile

ui-build:                  ## build the web dashboard into castle_steward_engine/ui/
	pnpm --dir web run build

ui-check:                  ## check generated types, type-check, test, and build the web dashboard
	pnpm --dir web run check

wheel: ui-build            ## build a standalone wheel with bundled UI, review tools, skills, requirements lock, and Python pin
	@set -eu; tools=castle_steward_engine/_review_tools; skills=castle_steward_coding/_skills; \
	cleanup() { rm -rf build castle_steward_engine/_install_meta "$$tools" "$$skills"; }; \
	trap cleanup EXIT; cleanup; \
	mkdir -p castle_steward_engine/_install_meta "$$skills/pr-retrospective"; \
	for skill in request-human-code-review request-human-html-review; do \
		mkdir -p "$$tools/$$skill"; \
		cp -R ".agent-layer/skills-imported/$$skill/scripts" "$$tools/$$skill/"; \
	done; \
	cp ".agent-layer/skills-imported/pr-retrospective/SKILL.md" "$$skills/pr-retrospective/SKILL.md"; \
	find "$$tools" -name __pycache__ -prune -exec rm -rf {} +; \
	uv export --frozen --no-dev --no-emit-project -o castle_steward_engine/_install_meta/requirements.txt; \
	printf '%s\n' '$(PYTHON_VERSION)' > castle_steward_engine/_install_meta/python-version.txt; \
	STEW_ENGINE_BUILD_VERSION="$(or $(STEW_ENGINE_BUILD_VERSION),0.1.0.dev$$(date -u +%Y%m%d%H%M%S))" \
	uv build --wheel --out-dir "$(WHEEL_OUT_DIR)"

wheel-smoke:               ## build N and N+1 wheels in temp dirs and smoke-test install.sh, auto-update, CLI, HTTP/UI, and bundled reviews
	@set -eu; tmp="$$(mktemp -d)"; tmp_next="$$(mktemp -d)"; trap 'rm -rf "$$tmp" "$$tmp_next"' EXIT; \
	ts="$$(date -u +%Y%m%d%H%M%S)"; \
	$(MAKE) wheel WHEEL_OUT_DIR="$$tmp" STEW_ENGINE_BUILD_VERSION="0.1.0.dev$${ts}"; \
	$(MAKE) wheel WHEEL_OUT_DIR="$$tmp_next" STEW_ENGINE_BUILD_VERSION="0.1.1.dev$${ts}"; \
	(cd "$$tmp" && if command -v sha256sum >/dev/null 2>&1; then sha256sum *.whl; else shasum -a 256 *.whl; fi > checksums.txt); \
	STEW_ENGINE_SMOKE_DIR="$$tmp" STEW_ENGINE_SMOKE_NEXT_DIR="$$tmp_next" $(BIN)/pytest -q tests/test_wheel_smoke.py

hooks: install             ## install the pre-commit and pre-push git hooks
	$(BIN)/pre-commit install --install-hooks

hooks-check:               ## both hook stages on every project file, tracked or not
	git ls-files -co --exclude-standard -z | xargs -0 $(BIN)/pre-commit run --show-diff-on-failure --hook-stage pre-commit --files
	git ls-files -co --exclude-standard -z | xargs -0 $(BIN)/pre-commit run --hook-stage pre-push --files

fmt:                       ## auto-fix lint, then format
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

check:                     ## non-mutating: uv lock --check, ruff, ui-check, mypy, pytest
	uv lock --check
	$(BIN)/ruff format --check .
	$(BIN)/ruff check .
	$(MAKE) ui-check
	$(MAKE) check-python

check-python:              ## type-check packages and run tests
	$(BIN)/mypy
	$(BIN)/pytest -q
