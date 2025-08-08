"""Tests for search tools functionality"""

from unittest.mock import Mock, patch

import pytest
from search_tools import CourseOutlineTool, CourseSearchTool, ToolManager
from vector_store import SearchResults


def assert_tool_response_format(response: str):
    """Assert tool response is properly formatted"""
    assert isinstance(response, str)
    assert len(response) > 0
    # Should contain course/lesson context
    assert any(
        keyword in response.lower() for keyword in ["course", "lesson", "building"]
    )


class TestCourseSearchTool:
    """Test CourseSearchTool functionality"""

    def test_get_tool_definition(self, course_search_tool):
        """Test that tool definition is correctly formatted"""
        definition = course_search_tool.get_tool_definition()

        assert definition["name"] == "search_course_content"
        assert "description" in definition
        assert "input_schema" in definition

        schema = definition["input_schema"]
        assert schema["type"] == "object"
        assert "query" in schema["properties"]
        assert "course_name" in schema["properties"]
        assert "lesson_number" in schema["properties"]
        assert schema["required"] == ["query"]

    def test_execute_basic_query(self, course_search_tool):
        """Test basic query execution without filters"""
        result = course_search_tool.execute("computer use")

        assert isinstance(result, str)
        assert len(result) > 0
        # Should not be an error message
        assert not result.startswith("No relevant content found")
        # Should contain course/lesson context
        assert_tool_response_format(result)

    def test_execute_with_course_filter(self, course_search_tool):
        """Test query execution with course name filter"""
        result = course_search_tool.execute(
            query="anthropic", course_name="Building"  # Partial course name
        )

        assert isinstance(result, str)
        assert len(result) > 0
        # Should contain course information
        assert "Building Towards Computer Use with Anthropic" in result

    def test_execute_with_lesson_filter(self, course_search_tool):
        """Test query execution with lesson number filter"""
        result = course_search_tool.execute(query="anthropic", lesson_number=0)

        assert isinstance(result, str)
        assert len(result) > 0
        # Should contain lesson information
        assert "Lesson 0" in result

    def test_execute_with_both_filters(self, course_search_tool):
        """Test query execution with both course and lesson filters"""
        result = course_search_tool.execute(
            query="anthropic", course_name="Building", lesson_number=1
        )

        assert isinstance(result, str)
        assert len(result) > 0

    def test_execute_invalid_course_name(self, course_search_tool):
        """Test handling of invalid course name"""
        result = course_search_tool.execute(
            query="test", course_name="NonExistentCourse"
        )

        assert isinstance(result, str)
        assert "No course found matching 'NonExistentCourse'" in result

    def test_execute_no_results(self, course_search_tool):
        """Test handling when no results are found"""
        result = course_search_tool.execute(
            query="zzzznonexistenttermzzzz"  # Unlikely to match anything
        )

        assert isinstance(result, str)
        assert "No relevant content found" in result

    def test_execute_empty_database(self, empty_course_search_tool):
        """Test execution with empty database"""
        result = empty_course_search_tool.execute("anything")

        assert isinstance(result, str)
        assert "No relevant content found" in result

    def test_format_results_basic(self, course_search_tool):
        """Test result formatting"""
        # Mock SearchResults
        mock_results = SearchResults(
            documents=["Test document content"],
            metadata=[{"course_title": "Test Course", "lesson_number": 1}],
            distances=[0.1],
        )

        formatted = course_search_tool._format_results(mock_results)

        assert isinstance(formatted, str)
        assert "Test Course" in formatted
        assert "Lesson 1" in formatted
        assert "Test document content" in formatted

    def test_format_results_no_lesson(self, course_search_tool):
        """Test result formatting without lesson number"""
        mock_results = SearchResults(
            documents=["Test document content"],
            metadata=[
                {
                    "course_title": "Test Course"
                    # No lesson_number
                }
            ],
            distances=[0.1],
        )

        formatted = course_search_tool._format_results(mock_results)

        assert isinstance(formatted, str)
        assert "Test Course" in formatted
        assert "Test document content" in formatted

    def test_get_lesson_link_success(self, course_search_tool, sample_course_data):
        """Test successful lesson link retrieval"""
        course, _ = sample_course_data
        link = course_search_tool._get_lesson_link(course.title, 0)

        # Should return the lesson link from our sample data
        assert link == course.lessons[0].lesson_link

    def test_get_lesson_link_no_lesson_number(
        self, course_search_tool, sample_course_data
    ):
        """Test lesson link retrieval with no lesson number"""
        course, _ = sample_course_data
        link = course_search_tool._get_lesson_link(course.title, None)

        assert link is None

    def test_get_lesson_link_invalid_course(self, course_search_tool):
        """Test lesson link retrieval with invalid course"""
        link = course_search_tool._get_lesson_link("NonExistentCourse", 1)

        assert link is None

    def test_last_sources_tracking(self, course_search_tool):
        """Test that last_sources are properly tracked"""
        # Execute a search
        result = course_search_tool.execute("computer")

        # Check that sources were tracked
        sources = course_search_tool.last_sources
        assert isinstance(sources, list)

        if len(sources) > 0:
            # Verify source structure
            source = sources[0]
            assert "text" in source
            assert "url" in source

    def test_vector_store_error_handling(self, course_search_tool):
        """Test handling of vector store errors"""
        # Mock the vector store to return an error
        with patch.object(course_search_tool.store, "search") as mock_search:
            mock_search.return_value = SearchResults.empty("Database error")

            result = course_search_tool.execute("test query")

            assert isinstance(result, str)
            assert "Database error" in result


class TestCourseOutlineTool:
    """Test CourseOutlineTool functionality"""

    def test_get_tool_definition(self, populated_vector_store):
        """Test that outline tool definition is correctly formatted"""
        outline_tool = CourseOutlineTool(populated_vector_store)
        definition = outline_tool.get_tool_definition()

        assert definition["name"] == "get_course_outline"
        assert "description" in definition
        assert "input_schema" in definition

        schema = definition["input_schema"]
        assert schema["type"] == "object"
        assert "course_title" in schema["properties"]
        assert schema["required"] == ["course_title"]

    def test_execute_valid_course(self, populated_vector_store, sample_course_data):
        """Test outline execution with valid course"""
        course, _ = sample_course_data
        outline_tool = CourseOutlineTool(populated_vector_store)

        result = outline_tool.execute(course.title)

        assert isinstance(result, str)
        assert course.title in result
        assert course.instructor in result
        assert course.course_link in result

        # Should contain lesson information
        for lesson in course.lessons:
            assert f"Lesson {lesson.lesson_number}: {lesson.title}" in result

    def test_execute_partial_course_name(
        self, populated_vector_store, sample_course_data
    ):
        """Test outline execution with partial course name"""
        outline_tool = CourseOutlineTool(populated_vector_store)

        result = outline_tool.execute("Building")  # Partial name

        assert isinstance(result, str)
        assert "Building Towards Computer Use with Anthropic" in result

    def test_execute_no_matching_course(self, populated_vector_store):
        """Test outline execution with non-existent course"""
        outline_tool = CourseOutlineTool(populated_vector_store)

        result = outline_tool.execute("NonExistentCourse")

        assert isinstance(result, str)
        assert "No courses found matching 'NonExistentCourse'" in result

    def test_execute_empty_catalog(self, empty_vector_store):
        """Test outline execution with empty catalog"""
        outline_tool = CourseOutlineTool(empty_vector_store)

        result = outline_tool.execute("anything")

        assert isinstance(result, str)
        assert "No courses found in the catalog" in result

    def test_format_course_outline(self, populated_vector_store, sample_course_data):
        """Test course outline formatting"""
        course, _ = sample_course_data
        outline_tool = CourseOutlineTool(populated_vector_store)

        course_dict = {
            "title": course.title,
            "metadata": {
                "course_link": course.course_link,
                "instructor": course.instructor,
                "lessons_json": '[{"lesson_number": 0, "lesson_title": "Introduction", "lesson_link": "test-link"}]',
            },
        }

        result = outline_tool._format_course_outline(course_dict)

        assert isinstance(result, str)
        assert course.title in result
        assert course.instructor in result
        assert course.course_link in result
        assert "Lesson 0: Introduction" in result


class TestToolManager:
    """Test ToolManager functionality"""

    def test_register_tool(self):
        """Test tool registration"""
        manager = ToolManager()
        mock_tool = Mock()
        mock_tool.get_tool_definition.return_value = {"name": "test_tool"}

        manager.register_tool(mock_tool)

        assert "test_tool" in manager.tools
        assert manager.tools["test_tool"] == mock_tool

    def test_register_tool_no_name(self):
        """Test tool registration without name raises error"""
        manager = ToolManager()
        mock_tool = Mock()
        mock_tool.get_tool_definition.return_value = {}  # No name

        with pytest.raises(ValueError, match="Tool must have a 'name'"):
            manager.register_tool(mock_tool)

    def test_get_tool_definitions(self, tool_manager):
        """Test getting all tool definitions"""
        definitions = tool_manager.get_tool_definitions()

        assert isinstance(definitions, list)
        assert len(definitions) > 0

        # Should contain search tool definition
        search_def = next(
            (d for d in definitions if d["name"] == "search_course_content"), None
        )
        assert search_def is not None

    def test_execute_tool_success(self, tool_manager):
        """Test successful tool execution"""
        result = tool_manager.execute_tool("search_course_content", query="test")

        assert isinstance(result, str)
        assert len(result) > 0

    def test_execute_tool_not_found(self, tool_manager):
        """Test execution of non-existent tool"""
        result = tool_manager.execute_tool("nonexistent_tool", query="test")

        assert result == "Tool 'nonexistent_tool' not found"

    def test_get_last_sources(self, tool_manager):
        """Test getting last sources from tool manager"""
        # Execute a search to generate sources
        tool_manager.execute_tool("search_course_content", query="computer")

        sources = tool_manager.get_last_sources()
        assert isinstance(sources, list)

    def test_reset_sources(self, tool_manager):
        """Test resetting sources"""
        # Execute a search to generate sources
        tool_manager.execute_tool("search_course_content", query="computer")

        # Verify sources exist
        sources = tool_manager.get_last_sources()
        if len(sources) > 0:
            # Reset sources
            tool_manager.reset_sources()

            # Verify sources are cleared
            sources_after_reset = tool_manager.get_last_sources()
            assert len(sources_after_reset) == 0
