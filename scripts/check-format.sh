#!/bin/bash

echo "🔍 Checking code formatting (without making changes)..."

echo "📦 Checking Black formatting..."
if uv run black . --check --diff; then
    echo "✅ Black formatting is correct"
else
    echo "❌ Black formatting issues found"
    exit 1
fi

echo "📋 Checking isort import order..."
if uv run isort . --check-only --diff; then
    echo "✅ Import order is correct"
else
    echo "❌ Import order issues found"
    exit 1
fi

echo "✅ Code formatting check complete!"