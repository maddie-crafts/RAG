import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Protocol

from vector_store import SearchResults, VectorStore


class Tool(ABC):
    """Abstract base class for all tools"""

    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        pass

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters"""
        pass


class CourseSearchTool(Tool):
    """Tool for searching course content with semantic course name matching"""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources = []  # Track structured sources from last search

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "search_course_content",
            "description": "Search course materials with smart course name matching and lesson filtering",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for in the course content",
                    },
                    "course_name": {
                        "type": "string",
                        "description": "Course title (partial matches work, e.g. 'MCP', 'Introduction')",
                    },
                    "lesson_number": {
                        "type": "integer",
                        "description": "Specific lesson number to search within (e.g. 1, 2, 3)",
                    },
                },
                "required": ["query"],
            },
        }

    def execute(
        self,
        query: str,
        course_name: Optional[str] = None,
        lesson_number: Optional[int] = None,
    ) -> str:
        """
        Execute the search tool with given parameters.

        Args:
            query: What to search for
            course_name: Optional course filter
            lesson_number: Optional lesson filter

        Returns:
            Formatted search results or error message
        """

        # Use the vector store's unified search interface
        results = self.store.search(
            query=query, course_name=course_name, lesson_number=lesson_number
        )

        # Handle errors
        if results.error:
            return results.error

        # Handle empty results
        if results.is_empty():
            filter_info = ""
            if course_name:
                filter_info += f" in course '{course_name}'"
            if lesson_number:
                filter_info += f" in lesson {lesson_number}"
            return f"No relevant content found{filter_info}."

        # Format and return results
        return self._format_results(results)

    def _format_results(self, results: SearchResults) -> str:
        """Format search results with course and lesson context"""
        formatted = []
        sources = []  # Track structured sources for the UI

        for doc, meta in zip(results.documents, results.metadata):
            course_title = meta.get("course_title", "unknown")
            lesson_num = meta.get("lesson_number")

            # Build context header
            header = f"[{course_title}"
            if lesson_num is not None:
                header += f" - Lesson {lesson_num}"
            header += "]"

            # Build source for the UI - now includes lesson link if available
            source_text = course_title
            if lesson_num is not None:
                source_text += f" - Lesson {lesson_num}"

            # Get lesson link if available
            lesson_link = self._get_lesson_link(course_title, lesson_num)

            source_obj = {"text": source_text, "url": lesson_link}
            sources.append(source_obj)

            formatted.append(f"{header}\n{doc}")

        # Store structured sources for retrieval
        self.last_sources = sources

        return "\n\n".join(formatted)

    def _get_lesson_link(
        self, course_title: str, lesson_number: Optional[int]
    ) -> Optional[str]:
        """Retrieve lesson link from course catalog"""
        if lesson_number is None:
            return None

        try:
            # Query the course catalog for this course
            catalog_results = self.store.course_catalog.get(ids=[course_title])

            if (
                catalog_results
                and catalog_results.get("metadatas")
                and len(catalog_results["metadatas"]) > 0
            ):

                metadata = catalog_results["metadatas"][0]
                lessons_json = metadata.get("lessons_json")

                if lessons_json:
                    lessons = json.loads(lessons_json)
                    # Find the lesson with matching number
                    for lesson in lessons:
                        if lesson.get("lesson_number") == lesson_number:
                            return lesson.get("lesson_link")
        except Exception as e:
            print(f"Error retrieving lesson link: {e}")

        return None


class CourseOutlineTool(Tool):
    """Tool for retrieving course outlines including lesson structure"""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "get_course_outline",
            "description": "Get the complete outline of a course including title, link, and all lessons",
            "input_schema": {
                "type": "object",
                "properties": {
                    "course_title": {
                        "type": "string",
                        "description": "Course title to get the outline for (partial matches work)",
                    }
                },
                "required": ["course_title"],
            },
        }

    def execute(self, course_title: str) -> str:
        """
        Execute the course outline tool.

        Args:
            course_title: Course title to get outline for

        Returns:
            Formatted course outline or error message
        """
        try:
            # Search for matching courses in the catalog
            catalog_results = self.store.course_catalog.get()

            if not catalog_results or not catalog_results.get("ids"):
                return "No courses found in the catalog."

            # Find courses that match the title (case-insensitive partial match)
            matching_courses = []
            course_title_lower = course_title.lower()

            for i, course_id in enumerate(catalog_results["ids"]):
                if course_title_lower in course_id.lower():
                    metadata = (
                        catalog_results["metadatas"][i]
                        if catalog_results.get("metadatas")
                        else {}
                    )
                    matching_courses.append({"title": course_id, "metadata": metadata})

            if not matching_courses:
                return f"No courses found matching '{course_title}'. Available courses: {', '.join(catalog_results['ids'])}"

            # If multiple matches, use the best match or return the first one
            course = matching_courses[0]

            # Format the course outline
            return self._format_course_outline(course)

        except Exception as e:
            return f"Error retrieving course outline: {str(e)}"

    def _format_course_outline(self, course: Dict) -> str:
        """Format a course outline with title, link, and lessons"""
        title = course["title"]
        metadata = course["metadata"]

        # Start building the outline
        outline = f"**Course:** {title}\n"

        # Add course link if available
        course_link = metadata.get("course_link")
        if course_link:
            outline += f"**Course Link:** {course_link}\n"

        # Add instructor if available
        instructor = metadata.get("instructor")
        if instructor:
            outline += f"**Instructor:** {instructor}\n"

        outline += "\n**Lessons:**\n"

        # Parse and format lessons
        lessons_json = metadata.get("lessons_json")
        if lessons_json:
            try:
                lessons = json.loads(lessons_json)
                if lessons:
                    for lesson in lessons:
                        lesson_num = lesson.get("lesson_number", "?")
                        lesson_title = lesson.get("lesson_title", "Untitled")
                        outline += f"- Lesson {lesson_num}: {lesson_title}\n"
                else:
                    outline += "- No lesson information available\n"
            except json.JSONDecodeError:
                outline += "- Error parsing lesson information\n"
        else:
            outline += "- No lesson information available\n"

        return outline


class ToolManager:
    """Manages available tools for the AI"""

    def __init__(self):
        self.tools = {}

    def register_tool(self, tool: Tool):
        """Register any tool that implements the Tool interface"""
        tool_def = tool.get_tool_definition()
        tool_name = tool_def.get("name")
        if not tool_name:
            raise ValueError("Tool must have a 'name' in its definition")
        self.tools[tool_name] = tool

    def get_tool_definitions(self) -> list:
        """Get all tool definitions for Anthropic tool calling"""
        return [tool.get_tool_definition() for tool in self.tools.values()]

    def execute_tool(self, tool_name: str, **kwargs) -> str:
        """Execute a tool by name with given parameters"""
        if tool_name not in self.tools:
            return f"Tool '{tool_name}' not found"

        print(f"DEBUG: Executing tool '{tool_name}' with kwargs: {kwargs}")
        result = self.tools[tool_name].execute(**kwargs)
        print(f"DEBUG: Tool '{tool_name}' returned: {result[:200]}...")
        return result

    def get_last_sources(self) -> list:
        """Get sources from the last search operation"""
        # Check all tools for last_sources attribute
        for tool in self.tools.values():
            if hasattr(tool, "last_sources") and tool.last_sources:
                return tool.last_sources
        return []

    def reset_sources(self):
        """Reset sources from all tools that track sources"""
        for tool in self.tools.values():
            if hasattr(tool, "last_sources"):
                tool.last_sources = []
