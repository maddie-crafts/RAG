"""Test fixtures and configuration for RAG system tests"""

import os
import shutil
from unittest.mock import Mock, patch, AsyncMock
from typing import List, Dict, Any, Union, Optional
from fastapi.testclient import TestClient
from fastapi import FastAPI
from pydantic import BaseModel

# Add backend to path for imports
import sys
import tempfile
from typing import Any, Dict, List
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ai_generator import AIGenerator
from config import Config
from models import Course, CourseChunk, Lesson
from rag_system import RAGSystem
from search_tools import CourseSearchTool, ToolManager
from vector_store import VectorStore


# Sample course data for testing
@pytest.fixture
def sample_course_data():
    """Sample course and lesson data"""
    course = Course(
        title="Building Towards Computer Use with Anthropic",
        course_link="https://www.deeplearning.ai/short-courses/building-toward-computer-use-with-anthropic/",
        instructor="Colt Steele",
        lessons=[
            Lesson(
                lesson_number=0,
                title="Introduction",
                lesson_link="https://learn.deeplearning.ai/courses/building-toward-computer-use-with-anthropic/lesson/a6k0z/introduction",
            ),
            Lesson(
                lesson_number=1,
                title="Anthropic's Vision",
                lesson_link="https://learn.deeplearning.ai/courses/building-toward-computer-use-with-anthropic/lesson/b7l1a/vision",
            ),
        ],
    )

    chunks = [
        CourseChunk(
            content="Welcome to Building Toward Computer Use with Anthropic. This course covers computer use capabilities built using LLMs.",
            course_title=course.title,
            lesson_number=0,
            chunk_index=0,
        ),
        CourseChunk(
            content="Lesson 0 content: Anthropic made a recent breakthrough and released a model that could use a computer.",
            course_title=course.title,
            lesson_number=0,
            chunk_index=1,
        ),
        CourseChunk(
            content="Course Building Towards Computer Use with Anthropic Lesson 1 content: Anthropic's vision includes multimodal capabilities and tool usage.",
            course_title=course.title,
            lesson_number=1,
            chunk_index=2,
        ),
    ]

    return course, chunks


@pytest.fixture
def temp_chroma_db():
    """Temporary ChromaDB for testing"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def test_config(temp_chroma_db):
    """Test configuration with temp database"""
    config = Config()
    config.CHROMA_PATH = temp_chroma_db
    config.ANTHROPIC_API_KEY = "test-key"
    return config


@pytest.fixture
def populated_vector_store(test_config, sample_course_data):
    """Vector store populated with sample data"""
    course, chunks = sample_course_data
    vector_store = VectorStore(
        chroma_path=test_config.CHROMA_PATH,
        embedding_model=test_config.EMBEDDING_MODEL,
        max_results=test_config.MAX_RESULTS,
    )

    # Add course metadata and content
    vector_store.add_course_metadata(course)
    vector_store.add_course_content(chunks)

    return vector_store


@pytest.fixture
def empty_vector_store(test_config):
    """Empty vector store for testing edge cases"""
    return VectorStore(
        chroma_path=test_config.CHROMA_PATH,
        embedding_model=test_config.EMBEDDING_MODEL,
        max_results=test_config.MAX_RESULTS,
    )


@pytest.fixture
def course_search_tool(populated_vector_store):
    """CourseSearchTool with populated data"""
    return CourseSearchTool(populated_vector_store)


@pytest.fixture
def empty_course_search_tool(empty_vector_store):
    """CourseSearchTool with empty data"""
    return CourseSearchTool(empty_vector_store)


@pytest.fixture
def mock_anthropic_client():
    """Mock Anthropic client for testing"""
    with patch("anthropic.Anthropic") as mock_client:
        # Mock successful API response
        mock_response = Mock()
        mock_response.content = [Mock(text="Test AI response")]
        mock_response.stop_reason = "stop"

        mock_client.return_value.messages.create.return_value = mock_response
        yield mock_client


@pytest.fixture
def mock_tool_response():
    """Mock tool response for testing"""
    mock_response = Mock()
    mock_response.content = [
        Mock(
            type="tool_use",
            id="test-tool-id",
            name="search_course_content",
            input={"query": "test query"},
        )
    ]
    mock_response.stop_reason = "tool_use"
    return mock_response


@pytest.fixture
def ai_generator(test_config, mock_anthropic_client):
    """AI generator with mocked client"""
    return AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)


@pytest.fixture
def tool_manager(course_search_tool):
    """Tool manager with registered search tool"""
    manager = ToolManager()
    manager.register_tool(course_search_tool)
    return manager


@pytest.fixture
def rag_system(test_config):
    """RAG system for integration testing"""
    with (
        patch("rag_system.DocumentProcessor"),
        patch("rag_system.VectorStore"),
        patch("rag_system.AIGenerator"),
        patch("rag_system.SessionManager"),
    ):
        return RAGSystem(test_config)

# API Testing Fixtures

@pytest.fixture
def test_app():
    """Create a test FastAPI app without static file mounting issues"""
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.trustedhost import TrustedHostMiddleware
    from pydantic import BaseModel
    from typing import List, Optional, Union
    
    # Create test app without static file mounting
    app = FastAPI(title="Test Course Materials RAG System")
    
    # Add middleware
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )
    
    # Define models inline to avoid import issues
    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None
    
    class SourceItem(BaseModel):
        text: str
        url: Optional[str] = None
    
    class QueryResponse(BaseModel):
        answer: str
        sources: List[Union[str, SourceItem]]
        session_id: str
    
    class CourseStats(BaseModel):
        total_courses: int
        course_titles: List[str]
    
    # Mock RAG system for testing
    mock_rag_system = Mock()
    
    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id or "test-session-123"
            answer, sources = mock_rag_system.query(request.query, session_id)
            
            formatted_sources = []
            for source in sources:
                if isinstance(source, dict):
                    formatted_sources.append(SourceItem(text=source["text"], url=source.get("url")))
                else:
                    formatted_sources.append(source)
            
            return QueryResponse(
                answer=answer,
                sources=formatted_sources,
                session_id=session_id
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = mock_rag_system.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"]
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/")
    async def root():
        return {"message": "Test RAG System API"}
    
    # Store mock for access in tests
    app.state.mock_rag_system = mock_rag_system
    
    return app

@pytest.fixture
def test_client(test_app):
    """Test client for API endpoints"""
    return TestClient(test_app)

@pytest.fixture
def mock_rag_query_response():
    """Mock RAG system query response"""
    return (
        "This is a test answer about computer use with Anthropic.",
        [
            {
                "text": "Test course content about computer use capabilities.",
                "url": "https://example.com/lesson/1"
            },
            "Additional source context without URL"
        ]
    )

@pytest.fixture
def mock_course_analytics():
    """Mock course analytics data"""
    return {
        "total_courses": 2,
        "course_titles": [
            "Building Towards Computer Use with Anthropic",
            "Advanced AI Techniques"
        ]
    }

@pytest.fixture
def sample_query_requests():
    """Sample query request payloads"""
    return {
        "basic": {"query": "What is computer use?"},
        "with_session": {
            "query": "Tell me about Anthropic's vision",
            "session_id": "test-session-456"
        },
        "empty_query": {"query": ""},
        "long_query": {
            "query": "This is a very long query that tests how the system handles extensive input text and processes it through the RAG pipeline with multiple components"
        }
    }

# Helper functions for test assertions
def assert_search_results_valid(results):
    """Assert that search results are in expected format"""
    assert hasattr(results, "documents")
    assert hasattr(results, "metadata")
    assert hasattr(results, "distances")
    assert hasattr(results, "error")


def assert_tool_response_format(response: str):
    """Assert tool response is properly formatted"""
    assert isinstance(response, str)
    assert len(response) > 0
    # Should contain course/lesson context
    assert any(
        keyword in response.lower() for keyword in ["course", "lesson", "building"]
    )

def assert_api_response_format(response_data: dict, expected_fields: List[str]):
    """Assert API response contains expected fields"""
    for field in expected_fields:
        assert field in response_data, f"Missing field: {field}"
    
def assert_query_response_valid(response_data: dict):
    """Assert query response is properly formatted"""
    required_fields = ["answer", "sources", "session_id"]
    assert_api_response_format(response_data, required_fields)
    
    assert isinstance(response_data["answer"], str)
    assert len(response_data["answer"]) > 0
    assert isinstance(response_data["sources"], list)
    assert isinstance(response_data["session_id"], str)

def assert_course_stats_valid(response_data: dict):
    """Assert course statistics response is properly formatted"""
    required_fields = ["total_courses", "course_titles"]
    assert_api_response_format(response_data, required_fields)
    
    assert isinstance(response_data["total_courses"], int)
    assert response_data["total_courses"] >= 0
    assert isinstance(response_data["course_titles"], list)
