#!/bin/bash

echo "🚀 Running full quality check pipeline..."

# Format code first
echo "1️⃣ Formatting code..."
./scripts/format.sh

# Run linting
echo "2️⃣ Running linting checks..."
./scripts/lint.sh

# Run tests
echo "3️⃣ Running tests..."
./scripts/test.sh

echo "✅ Quality check pipeline complete!"