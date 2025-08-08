# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Starting the Application
```bash
# Quick start (recommended)
chmod +x run.sh
./run.sh

# Manual start
cd backend && uv run uvicorn app:app --reload --port 8000
```

### Environment Setup
```bash
# Install dependencies
uv sync

# Environment variables required in .env:
ANTHROPIC_API_KEY=your_key_here
```

### Package Management
**Always use `uv` for package management and running Python files - do not use pip or python directly.**
```bash
# Run Python files with uv
uv run python script.py

# Install packages with uv
uv add package_name
```

### Code Quality & Development Scripts
**Always run code quality checks before committing changes.**
```bash
# Format code (Black + isort)
./scripts/format.sh

# Check formatting without changes
./scripts/check-format.sh

# Run linting (flake8 + mypy)
./scripts/lint.sh

# Run tests
./scripts/test.sh

# Run full quality pipeline (format + lint + test)
./scripts/quality-check.sh
```

**Manual tool usage:**
```bash
# Format with Black
uv run black .

# Sort imports with isort
uv run isort .

# Check with flake8
uv run flake8 . --max-line-length=88 --extend-ignore=E203,W503

# Type check with mypy
uv run mypy backend/ --ignore-missing-imports

# Run tests with pytest
cd backend && uv run pytest -v
```

### Access Points
- Web Interface: http://localhost:8000
- API Documentation: http://localhost:8000/docs

## Architecture Overview

This is a full-stack RAG (Retrieval-Augmented Generation) system that processes course documents and provides AI-powered Q&A through a web interface.

### Core Architecture Pattern
The system follows a **tool-based RAG architecture** where Claude autonomously decides when to search the knowledge base vs. using general knowledge:

1. **Document Processing Pipeline**: `docs/` → `DocumentProcessor` → `ChromaDB` (with embeddings)
2. **Query Processing**: User query → `RAGSystem` → `AIGenerator` (Claude API) → potentially triggers `CourseSearchTool`
3. **Response Generation**: Search results (if needed) → Claude synthesis → Frontend display

### Key Components & Data Flow

**Backend Components**:
- `app.py`: FastAPI server and endpoints
- `rag_system.py`: Main orchestrator that coordinates all components
- `ai_generator.py`: Claude API client with tool execution handling
- `search_tools.py`: Tool system where Claude can search course content
- `vector_store.py`: ChromaDB interface for semantic search
- `document_processor.py`: Parses course files into structured chunks
- `session_manager.py`: Conversation history management
- `models.py`: Pydantic models (Course, Lesson, CourseChunk)

**Frontend**: Vanilla HTML/CSS/JS chat interface with course statistics sidebar

### Document Processing Expectations
Course documents in `/docs/` should follow this format:
```
Course Title: [title]
Course Link: [url]
Course Instructor: [name]

Lesson 0: Introduction
[content]

Lesson 1: Topic Name
[content]
```

Documents are chunked using sentence-based splitting with configurable overlap for context preservation.

### Configuration
All settings are centralized in `backend/config.py`:
- Chunk size/overlap for document processing
- ChromaDB paths and embedding model
- Claude model and conversation history limits

### Tool System Architecture
The system uses Anthropic's tool calling where Claude can invoke `search_course_content` tool when needed. The tool supports:
- General content search
- Course name filtering (partial matches work)
- Lesson number filtering
- Source attribution for UI display

### Session Management
Each conversation maintains context through session IDs, allowing for multi-turn conversations with relevant history passed to Claude.