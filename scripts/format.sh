#!/bin/bash

echo "🎨 Running code formatters..."

echo "📦 Running Black formatter..."
uv run black .

echo "📋 Running isort import sorter..."
uv run isort .

echo "✅ Code formatting complete!"