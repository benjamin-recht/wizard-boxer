# Minimal local + remote workflow (edit locally, run heavy jobs on REMOTE_HOST)
# Note: REMOTE_HOST may use csh/tcsh as its login shell, so remote commands run via `bash -lc`.

REMOTE_HOST ?= $(shell test -f .env && grep -E '^REMOTE_HOST=' .env | cut -d= -f2)
REMOTE_PATH ?= $(shell test -f .env && grep -E '^REMOTE_PATH=' .env | cut -d= -f2)

.PHONY: help setup sync remote remote-bg remote-status pull-results

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-15s %s\n", $$1, $$2}'

setup: ## Install Python environment locally with uv
	uv sync

sync: ## Sync code (not data/models/logs/.env) to remote server
	rsync -avz --delete \
	  --exclude /.venv --exclude /data --exclude /logs --exclude /models \
	  --exclude /.env --exclude /.git --exclude __pycache__ --exclude /results \
	  --exclude /uv.lock \
	  ./ "$(REMOTE_HOST):$(REMOTE_PATH)/"

remote: ## Run a command on the remote server: make remote CMD=".venv/bin/python 00_probe_together.py"
	ssh "$(REMOTE_HOST)" 'bash -lc "export UV_CACHE_DIR=$(REMOTE_PATH)/../.cache/uv HF_HOME=$(REMOTE_PATH)/../.cache/huggingface; cd $(REMOTE_PATH) && $(CMD)"'

remote-bg: ## Launch a long job in tmux on remote: make remote-bg NAME=mirrors CMD="..."
	ssh "$(REMOTE_HOST)" 'bash -lc "cd $(REMOTE_PATH) && mkdir -p logs && tmux new-session -d -s op-$(NAME) /bin/bash -c \"export UV_CACHE_DIR=$(REMOTE_PATH)/../.cache/uv HF_HOME=$(REMOTE_PATH)/../.cache/huggingface; $(CMD) >> logs/$(NAME).log 2>&1\""'

remote-status: ## Show active tmux jobs and recent remote logs
	ssh "$(REMOTE_HOST)" 'bash -lc "cd $(REMOTE_PATH) && (tmux ls 2>/dev/null || echo no active tmux sessions) && ls -lt logs/*.log 2>/dev/null | head -5 || true"'

pull-results: ## Pull metrics/reports from remote results/ to local results/
	mkdir -p results
	rsync -az "$(REMOTE_HOST):$(REMOTE_PATH)/results/" results/
