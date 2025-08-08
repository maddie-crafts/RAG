"""Tests for AI generator functionality"""

from unittest.mock import Mock, call, patch

import pytest
from ai_generator import AIGenerator
from search_tools import CourseSearchTool, ToolManager


class TestAIGenerator:
    """Test AIGenerator functionality"""

    def test_ai_generator_initialization(self, test_config):
        """Test AIGenerator initializes correctly"""
        with patch("anthropic.Anthropic") as mock_anthropic:
            ai_gen = AIGenerator(
                test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL
            )

            assert ai_gen.model == test_config.ANTHROPIC_MODEL
            assert ai_gen.base_params["model"] == test_config.ANTHROPIC_MODEL
            assert ai_gen.base_params["temperature"] == 0
            assert ai_gen.base_params["max_tokens"] == 800

            # Verify Anthropic client was initialized
            mock_anthropic.assert_called_once_with(
                api_key=test_config.ANTHROPIC_API_KEY
            )

    @patch("anthropic.Anthropic")
    def test_generate_response_without_tools(self, mock_anthropic_class, test_config):
        """Test basic response generation without tools"""
        # Setup mock client and response
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        mock_response = Mock()
        mock_response.content = [Mock(text="This is a test response")]
        mock_response.stop_reason = "stop"
        mock_client.messages.create.return_value = mock_response

        # Create AI generator and test
        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)
        result = ai_gen.generate_response("What is AI?")

        assert result == "This is a test response"

        # Verify API call was made correctly
        mock_client.messages.create.assert_called_once()
        call_args = mock_client.messages.create.call_args

        assert call_args[1]["model"] == test_config.ANTHROPIC_MODEL
        assert call_args[1]["messages"][0]["content"] == "What is AI?"
        assert call_args[1]["messages"][0]["role"] == "user"
        assert "tools" not in call_args[1]

    @patch("anthropic.Anthropic")
    def test_generate_response_with_conversation_history(
        self, mock_anthropic_class, test_config
    ):
        """Test response generation with conversation history"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        mock_response = Mock()
        mock_response.content = [Mock(text="Response with history")]
        mock_response.stop_reason = "stop"
        mock_client.messages.create.return_value = mock_response

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        history = "Previous conversation context"
        result = ai_gen.generate_response(
            "Follow-up question", conversation_history=history
        )

        assert result == "Response with history"

        # Verify history was included in system prompt
        call_args = mock_client.messages.create.call_args
        system_content = call_args[1]["system"]
        assert history in system_content

    @patch("anthropic.Anthropic")
    def test_generate_response_with_tools_no_tool_use(
        self, mock_anthropic_class, test_config, tool_manager
    ):
        """Test response generation with tools available but not used"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        mock_response = Mock()
        mock_response.content = [Mock(text="Direct response without tools")]
        mock_response.stop_reason = "stop"
        mock_client.messages.create.return_value = mock_response

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        tools = tool_manager.get_tool_definitions()
        result = ai_gen.generate_response(
            "General question", tools=tools, tool_manager=tool_manager
        )

        assert result == "Direct response without tools"

        # Verify tools were included in API call
        call_args = mock_client.messages.create.call_args
        assert "tools" in call_args[1]
        assert call_args[1]["tool_choice"] == {"type": "auto"}

    @patch("anthropic.Anthropic")
    def test_generate_response_with_single_tool_use(
        self, mock_anthropic_class, test_config, tool_manager
    ):
        """Test response generation with single round tool use"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Mock initial response with tool use (Round 1)
        mock_tool_content = Mock()
        mock_tool_content.type = "tool_use"
        mock_tool_content.id = "test-tool-id"
        mock_tool_content.name = "search_course_content"
        mock_tool_content.input = {"query": "test query"}

        mock_initial_response = Mock()
        mock_initial_response.content = [mock_tool_content]
        mock_initial_response.stop_reason = "tool_use"

        # Mock final response after tool execution (natural completion)
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="Response using tool results")]
        mock_final_response.stop_reason = "stop"

        # Setup client to return different responses on subsequent calls
        mock_client.messages.create.side_effect = [
            mock_initial_response,
            mock_final_response,
        ]

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        tools = tool_manager.get_tool_definitions()
        result = ai_gen.generate_response(
            "Search for computer use", tools=tools, tool_manager=tool_manager
        )

        assert result == "Response using tool results"

        # Verify two API calls were made (Round 1 tool use + Round 2 completion)
        assert mock_client.messages.create.call_count == 2

    @patch("anthropic.Anthropic")
    def test_multiple_tools_in_single_round(
        self, mock_anthropic_class, test_config, tool_manager
    ):
        """Test handling multiple tool executions in a single round"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Setup mock tool use response with multiple tools
        mock_tool_1 = Mock()
        mock_tool_1.type = "tool_use"
        mock_tool_1.id = "tool-1"
        mock_tool_1.name = "search_course_content"
        mock_tool_1.input = {"query": "query 1"}

        mock_tool_2 = Mock()
        mock_tool_2.type = "tool_use"
        mock_tool_2.id = "tool-2"
        mock_tool_2.name = "search_course_content"
        mock_tool_2.input = {"query": "query 2"}

        # First round with multiple tools
        mock_tool_response = Mock()
        mock_tool_response.content = [mock_tool_1, mock_tool_2]
        mock_tool_response.stop_reason = "tool_use"

        # Final response after tools
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="Multiple tools result")]
        mock_final_response.stop_reason = "stop"

        mock_client.messages.create.side_effect = [
            mock_tool_response,
            mock_final_response,
        ]

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        tools = tool_manager.get_tool_definitions()
        result = ai_gen.generate_response(
            "test query", tools=tools, tool_manager=tool_manager
        )

        assert result == "Multiple tools result"

        # Should make 2 API calls: Round 1 (multiple tools) + Round 2 (natural completion)
        assert mock_client.messages.create.call_count == 2

    def test_system_prompt_contains_required_elements(self, ai_generator):
        """Test that system prompt contains expected elements"""
        system_prompt = AIGenerator.SYSTEM_PROMPT

        # Check for key elements
        assert "tool usage guidelines" in system_prompt.lower()
        assert "search_course_content" in system_prompt
        assert "get_course_outline" in system_prompt
        assert "response protocol" in system_prompt.lower()
        # Check for sequential tool usage instructions
        assert "sequential tool usage" in system_prompt.lower()
        assert "2 rounds of tool calls" in system_prompt.lower()
        assert "round 1" in system_prompt.lower()
        assert "round 2" in system_prompt.lower()

    @patch("anthropic.Anthropic")
    def test_api_error_handling(self, mock_anthropic_class, test_config):
        """Test handling of API errors"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Mock API error
        mock_client.messages.create.side_effect = Exception("API Error")

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        with pytest.raises(Exception, match="API Error"):
            ai_gen.generate_response("test query")

    @patch("anthropic.Anthropic")
    def test_tool_manager_error_handling(self, mock_anthropic_class, test_config):
        """Test that tool manager errors are handled properly during sequential execution"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Setup mock tool use response
        mock_tool_content = Mock()
        mock_tool_content.type = "tool_use"
        mock_tool_content.id = "test-tool-id"
        mock_tool_content.name = "search_course_content"
        mock_tool_content.input = {"query": "test"}

        mock_tool_response = Mock()
        mock_tool_response.content = [mock_tool_content]
        mock_tool_response.stop_reason = "tool_use"

        # Final response after tool error handling
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="Error handled in sequential flow")]
        mock_final_response.stop_reason = "stop"

        mock_client.messages.create.side_effect = [
            mock_tool_response,
            mock_final_response,
        ]

        # Create mock tool manager that will return error string
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = (
            "Tool execution failed: nonexistent_tool not found"
        )
        mock_tools = [{"name": "search_course_content", "description": "Search tool"}]

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        result = ai_gen.generate_response(
            "test query", tools=mock_tools, tool_manager=mock_tool_manager
        )

        assert result == "Error handled in sequential flow"

        # Should make 2 API calls: Round 1 (tool use) + Round 2 (after tool results)
        assert mock_client.messages.create.call_count == 2

        # Verify tool error was passed to second API call
        second_call_args = mock_client.messages.create.call_args_list[1]
        messages = second_call_args[1]["messages"]
        tool_results_message = messages[-1]  # Last message should contain tool results
        assert tool_results_message["role"] == "user"
        # Tool results should contain the error message from tool execution
        assert isinstance(tool_results_message["content"], list)

    @patch("anthropic.Anthropic")
    def test_empty_api_key_handling(self, mock_anthropic_class):
        """Test behavior with empty API key"""
        # This should still create the client, but API calls will likely fail
        ai_gen = AIGenerator("", "claude-sonnet-4-20250514")

        mock_anthropic_class.assert_called_once_with(api_key="")
        assert ai_gen.model == "claude-sonnet-4-20250514"

    @patch("anthropic.Anthropic")
    def test_base_params_configuration(self, mock_anthropic_class, test_config):
        """Test that base parameters are configured correctly"""
        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        expected_params = {
            "model": test_config.ANTHROPIC_MODEL,
            "temperature": 0,
            "max_tokens": 800,
        }

        assert ai_gen.base_params == expected_params

    @patch("anthropic.Anthropic")
    def test_sequential_tool_calling_two_rounds(
        self, mock_anthropic_class, test_config, tool_manager
    ):
        """Test sequential tool calling across two rounds"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Round 1: Tool use response
        mock_tool_1 = Mock()
        mock_tool_1.type = "tool_use"
        mock_tool_1.id = "round1-tool-id"
        mock_tool_1.name = "get_course_outline"
        mock_tool_1.input = {"course_name": "Python Course"}

        round1_response = Mock()
        round1_response.content = [mock_tool_1]
        round1_response.stop_reason = "tool_use"

        # Round 2: Another tool use response
        mock_tool_2 = Mock()
        mock_tool_2.type = "tool_use"
        mock_tool_2.id = "round2-tool-id"
        mock_tool_2.name = "search_course_content"
        mock_tool_2.input = {"query": "advanced functions"}

        round2_response = Mock()
        round2_response.content = [mock_tool_2]
        round2_response.stop_reason = "tool_use"

        # Final response (max rounds reached)
        final_response = Mock()
        mock_text_content = Mock()
        mock_text_content.text = "Based on both searches, here's the answer"
        final_response.content = [mock_text_content]
        final_response.stop_reason = "stop"

        # Setup sequence of API calls
        mock_client.messages.create.side_effect = [
            round1_response,
            round2_response,
            final_response,
        ]

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        tools = tool_manager.get_tool_definitions()
        result = ai_gen.generate_response(
            "Complex multi-part question", tools=tools, tool_manager=tool_manager
        )

        assert result == "Based on both searches, here's the answer"
        # Should make 3 API calls: Round 1 + Round 2 + Final synthesis (max rounds reached)
        assert mock_client.messages.create.call_count == 3

        # Verify round-specific system prompts were used
        call_args_list = mock_client.messages.create.call_args_list
        round1_system = call_args_list[0][1]["system"]
        round2_system = call_args_list[1][1]["system"]

        assert "Round 1" in round1_system
        assert "Round 2" in round2_system

    @patch("anthropic.Anthropic")
    def test_early_termination_natural_completion(
        self, mock_anthropic_class, test_config, tool_manager
    ):
        """Test early termination when Claude naturally completes after first round"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Single response without tool use (natural completion)
        natural_response = Mock()
        natural_response.content = [Mock(text="I can answer this without tools")]
        natural_response.stop_reason = "stop"

        mock_client.messages.create.return_value = natural_response

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        tools = tool_manager.get_tool_definitions()
        result = ai_gen.generate_response(
            "Simple question", tools=tools, tool_manager=tool_manager
        )

        assert result == "I can answer this without tools"
        # Should make only 1 API call (natural completion)
        assert mock_client.messages.create.call_count == 1

    @patch("anthropic.Anthropic")
    def test_tool_execution_failure_handling(self, mock_anthropic_class, test_config):
        """Test handling of tool execution failures"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Mock API error during first round
        mock_client.messages.create.side_effect = Exception("API connection failed")

        # Create mock tool manager
        mock_tool_manager = Mock()
        mock_tools = [{"name": "search_course_content", "description": "Search tool"}]

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        result = ai_gen.generate_response(
            "Test query", tools=mock_tools, tool_manager=mock_tool_manager
        )

        # Should return error message
        assert "Error in round 1" in result
        assert "API connection failed" in result

    @patch("anthropic.Anthropic")
    def test_max_rounds_termination(
        self, mock_anthropic_class, test_config, tool_manager
    ):
        """Test termination when maximum rounds are reached"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Both rounds return tool use (forcing max rounds termination)
        tool_response = Mock()
        tool_response.content = [
            Mock(
                type="tool_use",
                id="test-id",
                name="search_course_content",
                input={"query": "test"},
            )
        ]
        tool_response.stop_reason = "tool_use"

        # Final response when max rounds reached
        final_response = Mock()
        mock_text_content = Mock()
        mock_text_content.text = "Max rounds reached response"
        final_response.content = [mock_text_content]
        final_response.stop_reason = "stop"

        mock_client.messages.create.side_effect = [
            tool_response,
            tool_response,
            final_response,
        ]

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        tools = tool_manager.get_tool_definitions()
        result = ai_gen.generate_response(
            "Complex question requiring multiple rounds",
            tools=tools,
            tool_manager=tool_manager,
        )

        assert result == "Max rounds reached response"
        # Should make 3 calls: Round 1 + Round 2 + Final (max reached)
        assert mock_client.messages.create.call_count == 3

    @patch("anthropic.Anthropic")
    def test_conversation_context_preservation(
        self, mock_anthropic_class, test_config, tool_manager
    ):
        """Test that conversation context is preserved across rounds"""
        mock_client = Mock()
        mock_anthropic_class.return_value = mock_client

        # Single tool use followed by natural completion
        tool_response = Mock()
        tool_response.content = [
            Mock(
                type="tool_use",
                id="test-id",
                name="search_course_content",
                input={"query": "test"},
            )
        ]
        tool_response.stop_reason = "tool_use"

        final_response = Mock()
        final_response.content = [Mock(text="Response with context")]
        final_response.stop_reason = "stop"

        mock_client.messages.create.side_effect = [tool_response, final_response]

        ai_gen = AIGenerator(test_config.ANTHROPIC_API_KEY, test_config.ANTHROPIC_MODEL)

        conversation_history = "Previous: User asked about Python basics"
        tools = tool_manager.get_tool_definitions()

        result = ai_gen.generate_response(
            "Follow-up question",
            conversation_history=conversation_history,
            tools=tools,
            tool_manager=tool_manager,
        )

        assert result == "Response with context"

        # Verify conversation history was included in system prompt
        first_call_args = mock_client.messages.create.call_args_list[0]
        system_content = first_call_args[1]["system"]
        assert conversation_history in system_content
