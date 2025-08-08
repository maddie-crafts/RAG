#!/bin/bash

echo "🔍 Running code linting checks..."

echo "🐍 Running flake8 linter..."
uv run flake8 . --max-line-length=88 --extend-ignore=E203,W503

echo "🔧 Running mypy type checker..."
uv run mypy backend/ --ignore-missing-imports

echo "✅ Linting checks complete!"