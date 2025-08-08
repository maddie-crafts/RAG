#!/bin/bash

echo "🧪 Running tests..."

cd backend
echo "🔬 Running pytest..."
uv run pytest -v

echo "✅ Test run complete!"