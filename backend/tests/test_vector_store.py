"""Tests for VectorStore functionality"""

import pytest
from models import Course, CourseChunk, Lesson
from vector_store import SearchResults, VectorStore


def assert_search_results_valid(results):
    """Assert that search results are in expected format"""
    assert hasattr(results, "documents")
    assert hasattr(results, "metadata")
    assert hasattr(results, "distances")
    assert hasattr(results, "error")


class TestVectorStore:
    """Test VectorStore data storage and retrieval"""

    def test_vector_store_initialization(self, test_config):
        """Test VectorStore initializes correctly"""
        vector_store = VectorStore(
            chroma_path=test_config.CHROMA_PATH,
            embedding_model=test_config.EMBEDDING_MODEL,
            max_results=test_config.MAX_RESULTS,
        )

        assert vector_store.max_results == test_config.MAX_RESULTS
        assert vector_store.course_catalog is not None
        assert vector_store.course_content is not None

    def test_add_course_metadata(self, empty_vector_store, sample_course_data):
        """Test adding course metadata to catalog"""
        course, _ = sample_course_data
        empty_vector_store.add_course_metadata(course)

        # Verify course was added
        course_titles = empty_vector_store.get_existing_course_titles()
        assert course.title in course_titles
        assert empty_vector_store.get_course_count() == 1

    def test_add_course_content(self, empty_vector_store, sample_course_data):
        """Test adding course content chunks"""
        course, chunks = sample_course_data
        empty_vector_store.add_course_metadata(course)
        empty_vector_store.add_course_content(chunks)

        # Test basic search to verify content was added
        results = empty_vector_store.search("computer use")
        assert_search_results_valid(results)
        assert not results.is_empty()
        assert len(results.documents) > 0

    def test_search_with_no_filters(self, populated_vector_store):
        """Test basic search without course/lesson filters"""
        results = populated_vector_store.search("computer")

        assert_search_results_valid(results)
        assert not results.is_empty()
        assert len(results.documents) > 0

        # Check that results contain expected content
        found_content = " ".join(results.documents).lower()
        assert "computer" in found_content

    def test_search_with_course_filter(self, populated_vector_store):
        """Test search with course name filter"""
        results = populated_vector_store.search(
            query="anthropic",
            course_name="Building Towards Computer Use",  # Partial match
        )

        assert_search_results_valid(results)
        assert not results.is_empty()

        # All results should be from the specified course
        for metadata in results.metadata:
            assert (
                "Building Towards Computer Use with Anthropic"
                in metadata["course_title"]
            )

    def test_search_with_lesson_filter(self, populated_vector_store):
        """Test search with lesson number filter"""
        results = populated_vector_store.search(query="anthropic", lesson_number=0)

        assert_search_results_valid(results)
        assert not results.is_empty()

        # All results should be from lesson 0
        for metadata in results.metadata:
            assert metadata["lesson_number"] == 0

    def test_search_with_both_filters(self, populated_vector_store):
        """Test search with both course and lesson filters"""
        results = populated_vector_store.search(
            query="anthropic", course_name="Building", lesson_number=1
        )

        assert_search_results_valid(results)

        if not results.is_empty():
            # Results should match both filters
            for metadata in results.metadata:
                assert (
                    "Building Towards Computer Use with Anthropic"
                    in metadata["course_title"]
                )
                assert metadata["lesson_number"] == 1

    def test_search_invalid_course_name(self, populated_vector_store):
        """Test search with non-existent course name"""
        results = populated_vector_store.search(
            query="test", course_name="NonExistentCourse"
        )

        assert_search_results_valid(results)
        assert results.error is not None
        assert "No course found matching" in results.error

    def test_search_empty_database(self, empty_vector_store):
        """Test search on empty database"""
        results = empty_vector_store.search("anything")

        assert_search_results_valid(results)
        assert results.is_empty()

    def test_resolve_course_name_exact_match(self, populated_vector_store):
        """Test course name resolution with exact match"""
        resolved = populated_vector_store._resolve_course_name(
            "Building Towards Computer Use with Anthropic"
        )
        assert resolved == "Building Towards Computer Use with Anthropic"

    def test_resolve_course_name_partial_match(self, populated_vector_store):
        """Test course name resolution with partial match"""
        resolved = populated_vector_store._resolve_course_name("Building")
        assert resolved == "Building Towards Computer Use with Anthropic"

    def test_resolve_course_name_no_match(self, populated_vector_store):
        """Test course name resolution with no match"""
        resolved = populated_vector_store._resolve_course_name("NonExistent")
        assert resolved is None

    def test_build_filter_no_parameters(self, populated_vector_store):
        """Test filter building with no parameters"""
        filter_dict = populated_vector_store._build_filter(None, None)
        assert filter_dict is None

    def test_build_filter_course_only(self, populated_vector_store):
        """Test filter building with course only"""
        filter_dict = populated_vector_store._build_filter("TestCourse", None)
        assert filter_dict == {"course_title": "TestCourse"}

    def test_build_filter_lesson_only(self, populated_vector_store):
        """Test filter building with lesson only"""
        filter_dict = populated_vector_store._build_filter(None, 1)
        assert filter_dict == {"lesson_number": 1}

    def test_build_filter_both_parameters(self, populated_vector_store):
        """Test filter building with both course and lesson"""
        filter_dict = populated_vector_store._build_filter("TestCourse", 1)
        expected = {"$and": [{"course_title": "TestCourse"}, {"lesson_number": 1}]}
        assert filter_dict == expected

    def test_get_course_link(self, populated_vector_store, sample_course_data):
        """Test retrieving course link"""
        course, _ = sample_course_data
        link = populated_vector_store.get_course_link(course.title)
        assert link == course.course_link

    def test_get_lesson_link(self, populated_vector_store, sample_course_data):
        """Test retrieving lesson link"""
        course, _ = sample_course_data
        link = populated_vector_store.get_lesson_link(course.title, 0)
        assert link == course.lessons[0].lesson_link

    def test_get_all_courses_metadata(self, populated_vector_store, sample_course_data):
        """Test getting all course metadata"""
        course, _ = sample_course_data
        metadata_list = populated_vector_store.get_all_courses_metadata()

        assert len(metadata_list) == 1
        metadata = metadata_list[0]
        assert metadata["title"] == course.title
        assert metadata["instructor"] == course.instructor
        assert "lessons" in metadata
        assert len(metadata["lessons"]) == len(course.lessons)

    def test_clear_all_data(self, populated_vector_store):
        """Test clearing all data from vector store"""
        # Verify data exists first
        assert populated_vector_store.get_course_count() > 0

        # Clear all data
        populated_vector_store.clear_all_data()

        # Verify data is cleared
        assert populated_vector_store.get_course_count() == 0
        results = populated_vector_store.search("anything")
        assert results.is_empty()


class TestSearchResults:
    """Test SearchResults data structure"""

    def test_search_results_from_chroma_valid(self):
        """Test creating SearchResults from valid ChromaDB results"""
        chroma_results = {
            "documents": [["doc1", "doc2"]],
            "metadatas": [[{"meta1": "value1"}, {"meta2": "value2"}]],
            "distances": [[0.1, 0.2]],
        }

        results = SearchResults.from_chroma(chroma_results)
        assert results.documents == ["doc1", "doc2"]
        assert results.metadata == [{"meta1": "value1"}, {"meta2": "value2"}]
        assert results.distances == [0.1, 0.2]
        assert results.error is None

    def test_search_results_from_chroma_empty(self):
        """Test creating SearchResults from empty ChromaDB results"""
        chroma_results = {"documents": [], "metadatas": [], "distances": []}

        results = SearchResults.from_chroma(chroma_results)
        assert results.documents == []
        assert results.metadata == []
        assert results.distances == []
        assert results.is_empty()

    def test_search_results_empty_with_error(self):
        """Test creating empty SearchResults with error message"""
        error_msg = "Test error message"
        results = SearchResults.empty(error_msg)

        assert results.documents == []
        assert results.metadata == []
        assert results.distances == []
        assert results.error == error_msg
        assert results.is_empty()

    def test_search_results_is_empty(self):
        """Test is_empty method"""
        # Empty results
        empty_results = SearchResults([], [], [])
        assert empty_results.is_empty()

        # Non-empty results
        non_empty_results = SearchResults(["doc"], [{}], [0.1])
        assert not non_empty_results.is_empty()
