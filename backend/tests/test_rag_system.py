"""Tests for RAG system integration"""

import os
import tempfile
from unittest.mock import MagicMock, Mock, patch

import pytest
from models import Course, CourseChunk, Lesson
from rag_system import RAGSystem


class TestRAGSystem:
    """Test RAGSystem end-to-end functionality"""

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_rag_system_initialization(
        self, mock_session, mock_ai, mock_vector, mock_doc, test_config
    ):
        """Test RAGSystem initializes all components correctly"""
        rag = RAGSystem(test_config)

        # Verify all components were initialized
        mock_doc.assert_called_once_with(
            test_config.CHUNK_SIZE, test_config.CHUNK_OVERLAP
        )
        mock_vector.assert_called_once_with(
            test_config.CHROMA_PATH,
            test_config.EMBEDDING_MODEL,
            test_config.MAX_RESULTS,
        )
        mock_ai.assert_called_once_with(
            test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL
        )
        mock_session.assert_called_once_with(test_config.MAX_HISTORY)

        # Verify tool manager and tools are set up
        assert rag.tool_manager is not None
        assert rag.search_tool is not None
        assert rag.outline_tool is not None

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_add_course_document_success(
        self,
        mock_session,
        mock_ai,
        mock_vector,
        mock_doc_processor,
        test_config,
        sample_course_data,
    ):
        """Test successful addition of a course document"""
        course, chunks = sample_course_data

        # Mock document processor
        mock_processor_instance = Mock()
        mock_doc_processor.return_value = mock_processor_instance
        mock_processor_instance.process_course_document.return_value = (course, chunks)

        # Mock vector store
        mock_vector_instance = Mock()
        mock_vector.return_value = mock_vector_instance

        rag = RAGSystem(test_config)

        # Test adding document
        result_course, num_chunks = rag.add_course_document("/fake/path/course.txt")

        assert result_course == course
        assert num_chunks == len(chunks)

        # Verify vector store methods were called
        mock_vector_instance.add_course_metadata.assert_called_once_with(course)
        mock_vector_instance.add_course_content.assert_called_once_with(chunks)

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_add_course_document_failure(
        self, mock_session, mock_ai, mock_vector, mock_doc_processor, test_config
    ):
        """Test handling of document processing failure"""
        # Mock document processor to raise exception
        mock_processor_instance = Mock()
        mock_doc_processor.return_value = mock_processor_instance
        mock_processor_instance.process_course_document.side_effect = Exception(
            "Processing error"
        )

        rag = RAGSystem(test_config)

        # Test adding document
        result_course, num_chunks = rag.add_course_document("/fake/path/course.txt")

        assert result_course is None
        assert num_chunks == 0

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    @patch("os.path.exists")
    @patch("os.listdir")
    def test_add_course_folder_success(
        self,
        mock_listdir,
        mock_exists,
        mock_session,
        mock_ai,
        mock_vector,
        mock_doc_processor,
        test_config,
        sample_course_data,
    ):
        """Test successful addition of course folder"""
        course, chunks = sample_course_data

        # Mock filesystem
        mock_exists.return_value = True
        mock_listdir.return_value = ["course1.txt", "course2.pdf", "notacourse.jpg"]

        # Mock document processor
        mock_processor_instance = Mock()
        mock_doc_processor.return_value = mock_processor_instance
        mock_processor_instance.process_course_document.return_value = (course, chunks)

        # Mock vector store
        mock_vector_instance = Mock()
        mock_vector.return_value = mock_vector_instance
        mock_vector_instance.get_existing_course_titles.return_value = (
            []
        )  # No existing courses

        rag = RAGSystem(test_config)

        # Test adding folder
        total_courses, total_chunks = rag.add_course_folder("/fake/folder")

        assert total_courses == 2  # Two valid course files
        assert total_chunks == 2 * len(chunks)  # Chunks from both courses

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_query_without_session(
        self, mock_session, mock_ai, mock_vector, mock_doc_processor, test_config
    ):
        """Test query processing without session context"""
        # Mock AI generator
        mock_ai_instance = Mock()
        mock_ai.return_value = mock_ai_instance
        mock_ai_instance.generate_response.return_value = "Test AI response"

        # Mock session manager
        mock_session_instance = Mock()
        mock_session.return_value = mock_session_instance
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(test_config)

        # Mock tool manager
        rag.tool_manager = Mock()
        rag.tool_manager.get_tool_definitions.return_value = []
        rag.tool_manager.get_last_sources.return_value = []

        # Test query
        response, sources = rag.query("What is computer use?")

        assert response == "Test AI response"
        assert sources == []

        # Verify AI was called correctly
        mock_ai_instance.generate_response.assert_called_once()
        call_args = mock_ai_instance.generate_response.call_args
        assert "What is computer use?" in call_args[1]["query"]

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_query_with_session(
        self, mock_session, mock_ai, mock_vector, mock_doc_processor, test_config
    ):
        """Test query processing with session context"""
        # Mock AI generator
        mock_ai_instance = Mock()
        mock_ai.return_value = mock_ai_instance
        mock_ai_instance.generate_response.return_value = "Contextual AI response"

        # Mock session manager
        mock_session_instance = Mock()
        mock_session.return_value = mock_session_instance
        mock_session_instance.get_conversation_history.return_value = (
            "Previous conversation"
        )

        rag = RAGSystem(test_config)

        # Mock tool manager
        rag.tool_manager = Mock()
        rag.tool_manager.get_tool_definitions.return_value = []
        rag.tool_manager.get_last_sources.return_value = [
            {"text": "Source 1", "url": "http://example.com"}
        ]

        # Test query with session
        response, sources = rag.query("Follow up question", session_id="test-session")

        assert response == "Contextual AI response"
        assert len(sources) == 1
        assert sources[0]["text"] == "Source 1"

        # Verify history was retrieved and exchange was added
        mock_session_instance.get_conversation_history.assert_called_once_with(
            "test-session"
        )
        mock_session_instance.add_exchange.assert_called_once_with(
            "test-session", "Follow up question", "Contextual AI response"
        )

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_query_with_tools_called(
        self, mock_session, mock_ai, mock_vector, mock_doc_processor, test_config
    ):
        """Test query processing when AI calls tools"""
        # Mock AI generator
        mock_ai_instance = Mock()
        mock_ai.return_value = mock_ai_instance
        mock_ai_instance.generate_response.return_value = "Response using tools"

        rag = RAGSystem(test_config)

        # Mock tool manager with realistic behavior
        rag.tool_manager = Mock()
        tool_definitions = [
            {"name": "search_course_content", "description": "Search courses"}
        ]
        rag.tool_manager.get_tool_definitions.return_value = tool_definitions
        rag.tool_manager.get_last_sources.return_value = [
            {"text": "Course: Test - Lesson 1", "url": "http://test.com"}
        ]

        # Test query
        response, sources = rag.query("Tell me about computer use in courses")

        assert response == "Response using tools"
        assert len(sources) == 1

        # Verify AI was called with tools
        call_args = mock_ai_instance.generate_response.call_args
        assert call_args[1]["tools"] == tool_definitions
        assert call_args[1]["tool_manager"] == rag.tool_manager

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_get_course_analytics(
        self, mock_session, mock_ai, mock_vector, mock_doc_processor, test_config
    ):
        """Test getting course analytics"""
        # Mock vector store
        mock_vector_instance = Mock()
        mock_vector.return_value = mock_vector_instance
        mock_vector_instance.get_course_count.return_value = 3
        mock_vector_instance.get_existing_course_titles.return_value = [
            "Course 1",
            "Course 2",
            "Course 3",
        ]

        rag = RAGSystem(test_config)

        # Test analytics
        analytics = rag.get_course_analytics()

        assert analytics["total_courses"] == 3
        assert len(analytics["course_titles"]) == 3
        assert "Course 1" in analytics["course_titles"]

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_tool_registration(
        self, mock_session, mock_ai, mock_vector, mock_doc_processor, test_config
    ):
        """Test that tools are properly registered"""
        rag = RAGSystem(test_config)

        # Check that tools are registered
        tool_definitions = rag.tool_manager.get_tool_definitions()

        # Should have at least search and outline tools
        tool_names = [tool["name"] for tool in tool_definitions]
        assert "search_course_content" in tool_names
        assert "get_course_outline" in tool_names

    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.SessionManager")
    def test_sources_reset_after_query(
        self, mock_session, mock_ai, mock_vector, mock_doc_processor, test_config
    ):
        """Test that sources are reset after each query"""
        mock_ai_instance = Mock()
        mock_ai.return_value = mock_ai_instance
        mock_ai_instance.generate_response.return_value = "Test response"

        rag = RAGSystem(test_config)

        # Mock tool manager
        rag.tool_manager = Mock()
        rag.tool_manager.get_tool_definitions.return_value = []
        rag.tool_manager.get_last_sources.return_value = [
            {"text": "Source", "url": "url"}
        ]

        # Test query
        response, sources = rag.query("Test query")

        # Verify sources were retrieved and then reset
        rag.tool_manager.get_last_sources.assert_called_once()
        rag.tool_manager.reset_sources.assert_called_once()


class TestRAGSystemIntegration:
    """Integration tests with minimal mocking"""

    def test_real_vector_store_integration(self, test_config, sample_course_data):
        """Test RAG system with real vector store (minimal mocking)"""
        with (
            patch("rag_system.DocumentProcessor") as mock_doc,
            patch("rag_system.AIGenerator") as mock_ai,
            patch("rag_system.SessionManager") as mock_session,
        ):

            # Mock only the components we don't want to test
            course, chunks = sample_course_data

            mock_doc_instance = Mock()
            mock_doc.return_value = mock_doc_instance
            mock_doc_instance.process_course_document.return_value = (course, chunks)

            mock_ai_instance = Mock()
            mock_ai.return_value = mock_ai_instance
            mock_ai_instance.generate_response.return_value = (
                "AI response with real search"
            )

            mock_session_instance = Mock()
            mock_session.return_value = mock_session_instance

            # Create RAG system (VectorStore will be real)
            rag = RAGSystem(test_config)

            # Add course data
            added_course, num_chunks = rag.add_course_document("/fake/path")
            assert added_course.title == course.title
            assert num_chunks == len(chunks)

            # Test query - this will use real vector store and search tools
            response, sources = rag.query("Tell me about computer use")

            # Verify AI was called with real tool definitions
            assert mock_ai_instance.generate_response.called
            call_args = mock_ai_instance.generate_response.call_args
            assert "tools" in call_args[1]

            # Tools should include search and outline tools
            tools = call_args[1]["tools"]
            tool_names = [tool["name"] for tool in tools]
            assert "search_course_content" in tool_names
            assert "get_course_outline" in tool_names

    def test_document_loading_integration(self, test_config):
        """Test document loading with real document processor"""
        with (
            patch("rag_system.VectorStore") as mock_vector,
            patch("rag_system.AIGenerator") as mock_ai,
            patch("rag_system.SessionManager") as mock_session,
            patch("os.path.exists") as mock_exists,
            patch("os.listdir") as mock_listdir,
        ):

            # Create temporary test file
            test_content = """Course Title: Test Integration Course
Course Link: https://test.com
Course Instructor: Test Instructor

Lesson 0: Introduction
This is test lesson content for integration testing.

Lesson 1: Advanced Topics
This is advanced content for testing purposes."""

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(test_content)
                temp_file_path = temp_file.name

            try:
                # Mock filesystem calls
                mock_exists.return_value = True
                mock_listdir.return_value = [os.path.basename(temp_file_path)]

                # Mock other components
                mock_vector_instance = Mock()
                mock_vector.return_value = mock_vector_instance
                mock_vector_instance.get_existing_course_titles.return_value = []

                # Create RAG system (DocumentProcessor will be real)
                rag = RAGSystem(test_config)

                # Test folder processing with real document processor
                with patch("os.path.join") as mock_join:
                    mock_join.return_value = temp_file_path

                    total_courses, total_chunks = rag.add_course_folder("/fake/folder")

                    assert total_courses == 1
                    assert (
                        total_chunks > 0
                    )  # Should have processed and chunked the content

                    # Verify vector store was called with processed data
                    mock_vector_instance.add_course_metadata.assert_called()
                    mock_vector_instance.add_course_content.assert_called()

                    # Check that course was processed correctly
                    call_args = mock_vector_instance.add_course_metadata.call_args[0][0]
                    assert call_args.title == "Test Integration Course"
                    assert call_args.instructor == "Test Instructor"
                    assert len(call_args.lessons) == 2

            finally:
                # Clean up temporary file
                os.unlink(temp_file_path)
