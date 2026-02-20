# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

S3 Vector Console — a web UI for querying AWS S3 Vectors. Built with FastAPI (backend) and connects to AWS S3 using a named AWS profile.

## Tech Stack

- **Python 3.12** (managed via `.python-version`)
- **FastAPI** — web framework and API layer
- **AWS S3 Vectors** — vector storage, accessed via AWS SDK (boto3) using a configured AWS profile
- **uv** — package manager (uses `pyproject.toml`, virtual env in `.venv/`)

## Commands

```bash
# Install dependencies
uv sync

# Run the dev server
uv run uvicorn main:app --reload

# Run tests
uv run pytest

# Run a single test
uv run pytest tests/test_file.py::test_name

# Add a dependency
uv add <package>
```

## Architecture

This is an early-stage project. The intended architecture:

- `main.py` — FastAPI application entrypoint
- AWS S3 vector operations use boto3 with a named AWS profile (not hardcoded credentials)
- The app serves as a console/UI for querying and browsing S3 vector indexes
