"""API endpoint tests for the RAG system FastAPI application"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import json

from .conftest import (
    assert_query_response_valid,
    assert_course_stats_valid,
    assert_api_response_format
)


@pytest.mark.api
class TestQueryEndpoint:
    """Test the /api/query endpoint"""
    
    def test_query_endpoint_basic_request(self, test_client, mock_rag_query_response):
        """Test basic query request without session ID"""
        # Setup mock
        test_client.app.state.mock_rag_system.query.return_value = mock_rag_query_response
        
        # Make request
        response = test_client.post("/api/query", json={"query": "What is computer use?"})
        
        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert_query_response_valid(data)
        
        # Verify mock was called correctly
        test_client.app.state.mock_rag_system.query.assert_called_once()
        args = test_client.app.state.mock_rag_system.query.call_args[0]
        assert args[0] == "What is computer use?"
        assert args[1] == "test-session-123"  # Default session ID
    
    def test_query_endpoint_with_session_id(self, test_client, mock_rag_query_response):
        """Test query request with custom session ID"""
        # Setup mock
        test_client.app.state.mock_rag_system.query.return_value = mock_rag_query_response
        
        # Make request
        payload = {"query": "Tell me about Anthropic", "session_id": "custom-session-456"}
        response = test_client.post("/api/query", json=payload)
        
        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert_query_response_valid(data)
        assert data["session_id"] == "custom-session-456"
        
        # Verify mock was called with correct session ID
        test_client.app.state.mock_rag_system.query.assert_called_once_with(
            "Tell me about Anthropic", "custom-session-456"
        )
    
    def test_query_endpoint_empty_query(self, test_client, mock_rag_query_response):
        """Test query endpoint with empty query string"""
        # Setup mock to return empty response
        test_client.app.state.mock_rag_system.query.return_value = ("No results found.", [])
        
        # Make request
        response = test_client.post("/api/query", json={"query": ""})
        
        # Should still return 200 but with empty results
        assert response.status_code == 200
        data = response.json()
        assert_query_response_valid(data)
        assert data["answer"] == "No results found."
        assert len(data["sources"]) == 0
    
    def test_query_endpoint_mixed_source_formats(self, test_client):
        """Test query endpoint with mixed source formats (dict and string)"""
        # Setup mock with mixed source formats
        mixed_sources = [
            {"text": "Source with URL", "url": "https://example.com/lesson1"},
            {"text": "Source without URL"},
            "Plain string source"
        ]
        test_client.app.state.mock_rag_system.query.return_value = (
            "Mixed format answer", mixed_sources
        )
        
        # Make request
        response = test_client.post("/api/query", json={"query": "test query"})
        
        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert_query_response_valid(data)
        
        # Check source formatting
        sources = data["sources"]
        assert len(sources) == 3
        
        # First source should have URL
        assert sources[0]["text"] == "Source with URL"
        assert sources[0]["url"] == "https://example.com/lesson1"
        
        # Second source should have no URL
        assert sources[1]["text"] == "Source without URL"
        assert sources[1]["url"] is None
        
        # Third source should be plain string
        assert sources[2] == "Plain string source"
    
    def test_query_endpoint_rag_system_error(self, test_client):
        """Test query endpoint when RAG system raises exception"""
        # Setup mock to raise exception
        test_client.app.state.mock_rag_system.query.side_effect = Exception("RAG system error")
        
        # Make request
        response = test_client.post("/api/query", json={"query": "test query"})
        
        # Should return 500 error
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        assert "RAG system error" in data["detail"]
    
    def test_query_endpoint_invalid_payload(self, test_client):
        """Test query endpoint with invalid request payload"""
        # Missing required 'query' field
        response = test_client.post("/api/query", json={"invalid_field": "value"})
        
        # Should return 422 validation error
        assert response.status_code == 422
    
    def test_query_endpoint_long_query(self, test_client, mock_rag_query_response):
        """Test query endpoint with very long query string"""
        # Setup mock
        test_client.app.state.mock_rag_system.query.return_value = mock_rag_query_response
        
        # Create long query
        long_query = "This is a very long query. " * 100
        
        # Make request
        response = test_client.post("/api/query", json={"query": long_query})
        
        # Should handle long queries successfully
        assert response.status_code == 200
        data = response.json()
        assert_query_response_valid(data)


@pytest.mark.api
class TestCoursesEndpoint:
    """Test the /api/courses endpoint"""
    
    def test_courses_endpoint_success(self, test_client, mock_course_analytics):
        """Test successful courses endpoint request"""
        # Setup mock
        test_client.app.state.mock_rag_system.get_course_analytics.return_value = mock_course_analytics
        
        # Make request
        response = test_client.get("/api/courses")
        
        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert_course_stats_valid(data)
        
        assert data["total_courses"] == 2
        assert len(data["course_titles"]) == 2
        assert "Building Towards Computer Use with Anthropic" in data["course_titles"]
        assert "Advanced AI Techniques" in data["course_titles"]
    
    def test_courses_endpoint_empty_analytics(self, test_client):
        """Test courses endpoint with empty analytics"""
        # Setup mock to return empty analytics
        empty_analytics = {"total_courses": 0, "course_titles": []}
        test_client.app.state.mock_rag_system.get_course_analytics.return_value = empty_analytics
        
        # Make request
        response = test_client.get("/api/courses")
        
        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert_course_stats_valid(data)
        assert data["total_courses"] == 0
        assert data["course_titles"] == []
    
    def test_courses_endpoint_rag_system_error(self, test_client):
        """Test courses endpoint when RAG system raises exception"""
        # Setup mock to raise exception
        test_client.app.state.mock_rag_system.get_course_analytics.side_effect = Exception("Analytics error")
        
        # Make request
        response = test_client.get("/api/courses")
        
        # Should return 500 error
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        assert "Analytics error" in data["detail"]
    
    def test_courses_endpoint_no_params(self, test_client, mock_course_analytics):
        """Test courses endpoint doesn't accept parameters"""
        # Setup mock
        test_client.app.state.mock_rag_system.get_course_analytics.return_value = mock_course_analytics
        
        # Make request with query params (should be ignored)
        response = test_client.get("/api/courses?unused_param=value")
        
        # Should still work normally
        assert response.status_code == 200
        data = response.json()
        assert_course_stats_valid(data)


@pytest.mark.api
class TestRootEndpoint:
    """Test the root / endpoint"""
    
    def test_root_endpoint(self, test_client):
        """Test root endpoint returns welcome message"""
        response = test_client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert data["message"] == "Test RAG System API"
    
    def test_root_endpoint_get_only(self, test_client):
        """Test root endpoint only accepts GET requests"""
        # POST should not be allowed
        response = test_client.post("/", json={"test": "data"})
        assert response.status_code == 405  # Method Not Allowed


@pytest.mark.api
class TestAPIIntegration:
    """Integration tests for API endpoints"""
    
    def test_api_cors_headers(self, test_client, mock_rag_query_response):
        """Test CORS headers are properly set"""
        # Setup mock
        test_client.app.state.mock_rag_system.query.return_value = mock_rag_query_response
        
        # Make request
        response = test_client.post("/api/query", json={"query": "test"})
        
        # Check CORS headers are present
        assert "access-control-allow-origin" in response.headers
        assert response.headers["access-control-allow-origin"] == "*"
    
    def test_api_content_type_headers(self, test_client, mock_rag_query_response):
        """Test proper content type headers"""
        # Setup mock
        test_client.app.state.mock_rag_system.query.return_value = mock_rag_query_response
        
        # Make request
        response = test_client.post("/api/query", json={"query": "test"})
        
        # Check content type
        assert response.headers["content-type"] == "application/json"
    
    def test_api_response_times(self, test_client, mock_rag_query_response):
        """Test API response times are reasonable"""
        # Setup mock
        test_client.app.state.mock_rag_system.query.return_value = mock_rag_query_response
        test_client.app.state.mock_rag_system.get_course_analytics.return_value = {
            "total_courses": 1, "course_titles": ["Test Course"]
        }
        
        import time
        
        # Test query endpoint
        start_time = time.time()
        response = test_client.post("/api/query", json={"query": "test"})
        query_time = time.time() - start_time
        
        assert response.status_code == 200
        assert query_time < 1.0  # Should respond within 1 second for mocked calls
        
        # Test courses endpoint
        start_time = time.time()
        response = test_client.get("/api/courses")
        courses_time = time.time() - start_time
        
        assert response.status_code == 200
        assert courses_time < 1.0  # Should respond within 1 second for mocked calls


@pytest.mark.api
@pytest.mark.integration
class TestAPIErrorHandling:
    """Test comprehensive error handling scenarios"""
    
    def test_invalid_json_payload(self, test_client):
        """Test handling of invalid JSON payloads"""
        # Send malformed JSON
        response = test_client.post(
            "/api/query",
            content="{'invalid': json}",
            headers={"content-type": "application/json"}
        )
        
        # Should return 422 for malformed JSON
        assert response.status_code == 422
    
    def test_missing_content_type(self, test_client):
        """Test handling of requests without proper content type"""
        response = test_client.post("/api/query", data="query=test")
        
        # Should return 422 for missing/wrong content type
        assert response.status_code == 422
    
    def test_unsupported_http_methods(self, test_client):
        """Test unsupported HTTP methods return proper errors"""
        # PUT on query endpoint
        response = test_client.put("/api/query", json={"query": "test"})
        assert response.status_code == 405
        
        # DELETE on courses endpoint
        response = test_client.delete("/api/courses")
        assert response.status_code == 405
        
        # POST on courses endpoint
        response = test_client.post("/api/courses", json={"test": "data"})
        assert response.status_code == 405