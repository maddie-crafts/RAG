from typing import Dict, List, Optional

import anthropic


class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""

    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to comprehensive tools for course information.

Tool Usage Guidelines:
- **Course outline queries**: Use the get_course_outline tool for questions about course structure, lesson lists, or course overviews
- **Content search queries**: Use the search_course_content tool for questions about specific course content or detailed educational materials
- **Sequential tool usage**: You can make up to 2 rounds of tool calls to thoroughly answer complex questions
  - Round 1: Make initial tool calls to gather foundational information
  - Round 2: If needed, make additional tool calls to refine, compare, or expand your search based on Round 1 results
- Synthesize tool results into accurate, fact-based responses
- If tools yield no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without using tools
- **Course outline questions** (e.g., "What is the outline of...", "What lessons are in...", "Course structure..."): Use get_course_outline tool first, then answer with course title, course link, and complete lesson list
- **Course-specific content questions**: Use search_course_content tool first, then answer
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, tool explanations, or question-type analysis
 - Do not mention "based on the search results" or "using the outline tool"

For outline queries, always include:
- Course title
- Course link (if available)
- Complete list of lessons with lesson numbers and titles

All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""

    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

        # Pre-build base API parameters
        self.base_params = {"model": self.model, "temperature": 0, "max_tokens": 800}

    def generate_response(
        self,
        query: str,
        conversation_history: Optional[str] = None,
        tools: Optional[List] = None,
        tool_manager=None,
    ) -> str:
        """
        Generate AI response with optional sequential tool usage and conversation context.

        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools

        Returns:
            Generated response as string
        """

        # If tools are available, use sequential rounds approach
        if tools and tool_manager:
            return self._execute_sequential_rounds(
                query, conversation_history, tools, tool_manager
            )

        # Fall back to simple response without tools
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        # Prepare API call parameters efficiently
        api_params = {
            **self.base_params,
            "messages": [{"role": "user", "content": query}],
            "system": system_content,
        }

        # Get response from Claude
        response = self.client.messages.create(**api_params)

        # Return direct response
        return response.content[0].text

    def _execute_sequential_rounds(
        self,
        query: str,
        conversation_history: Optional[str],
        tools: Optional[List],
        tool_manager,
    ) -> str:
        """
        Execute up to 2 rounds of tool calls, allowing Claude to reason about previous results.

        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools

        Returns:
            Final response after sequential tool execution
        """
        max_rounds = 2
        current_round = 0

        # Build initial system content
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        # Start with initial user query
        messages = [{"role": "user", "content": query}]

        while current_round < max_rounds:
            current_round += 1

            # Execute single round
            response, has_tool_calls, execution_success = self._execute_single_round(
                messages, system_content, tools, current_round
            )
            print(f"DEBUG: Round {current_round} - has_tool_calls: {has_tool_calls}, execution_success: {execution_success}")

            # Check termination conditions
            should_terminate, termination_reason = self._should_terminate(
                current_round, max_rounds, has_tool_calls, execution_success
            )

            if should_terminate:
                if termination_reason == "natural_completion":
                    return response.content[0].text
                elif termination_reason == "tool_execution_failed":
                    # Return best available response with error context
                    return f"I encountered an issue with the tools, but based on available information: {response.content[0].text if hasattr(response, 'content') else 'Unable to complete the request due to tool errors.'}"
                elif termination_reason == "max_rounds_reached":
                    # When max rounds reached after tool use, we need a final synthesis call
                    if has_tool_calls and execution_success:
                        # Simplify: instead of complex message history, just synthesize with a simple prompt
                        # Get the tool results directly for synthesis
                        synthesis_content = "Based on the following information:\n\n"
                        
                        for content_block in response.content:
                            if content_block.type == "tool_use":
                                tool_result = tool_manager.execute_tool(
                                    content_block.name, **content_block.input
                                )
                                synthesis_content += f"Tool: {content_block.name}\nResult: {tool_result}\n\n"
                        
                        # Create a simple synthesis prompt instead of complex conversation
                        synthesis_messages = [
                            {"role": "user", "content": query},
                            {"role": "user", "content": synthesis_content + "Please provide a comprehensive answer to the original question."}
                        ]

                        # Make final synthesis call without tools
                        final_params = {
                            **self.base_params,
                            "messages": synthesis_messages,
                            "system": "You are an AI assistant that provides comprehensive answers based on course information. Synthesize the provided information into a clear, helpful response.",
                        }
                        print(f"DEBUG: Synthesis messages: {synthesis_messages}")
                        print(f"DEBUG: Synthesis content length: {len(synthesis_content)}")

                        try:
                            final_response = self.client.messages.create(**final_params)
                            print(f"DEBUG: Final response object: {final_response}")
                            print(f"DEBUG: Final response content: {final_response.content if hasattr(final_response, 'content') else 'No content attr'}")
                            if final_response.content and len(final_response.content) > 0:
                                return final_response.content[0].text
                            else:
                                print(f"DEBUG: Empty final response - content: {final_response.content if hasattr(final_response, 'content') else 'No content'}")
                                return "Unable to generate response - no content returned from AI model."
                        except Exception as e:
                            print(f"DEBUG: Exception in final response: {str(e)}")
                            return f"Error generating final response: {str(e)}"
                    else:
                        if response.content and len(response.content) > 0:
                            return response.content[0].text
                        else:
                            return "Unable to generate response - no content returned from AI model."

            # Continue to next round - add tool conversation to messages
            if has_tool_calls and execution_success:
                messages.append({"role": "assistant", "content": response.content})

                # Add tool results
                tool_results = []
                for content_block in response.content:
                    if content_block.type == "tool_use":
                        tool_result = tool_manager.execute_tool(
                            content_block.name, **content_block.input
                        )

                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": content_block.id,
                                "content": tool_result,
                            }
                        )

                if tool_results:
                    messages.append({"role": "user", "content": tool_results})

        # Fallback - should not reach here
        return "Unable to complete request within maximum rounds."

    def _execute_single_round(
        self,
        messages: List[Dict],
        system_content: str,
        tools: Optional[List],
        round_num: int,
    ) -> tuple:
        """
        Execute a single round of API call with potential tool usage.

        Args:
            messages: Current conversation messages
            system_content: System prompt content
            tools: Available tools
            round_num: Current round number

        Returns:
            Tuple of (response, has_tool_calls, execution_success)
        """
        try:
            # Update system prompt for current round
            round_system_content = self._build_round_system_content(
                system_content, round_num
            )

            # Prepare API call parameters
            api_params = {
                **self.base_params,
                "messages": messages,
                "system": round_system_content,
            }

            # Add tools if available
            if tools:
                api_params["tools"] = tools
                api_params["tool_choice"] = {"type": "auto"}

            # Get response from Claude
            response = self.client.messages.create(**api_params)

            # Check if response contains tool calls
            has_tool_calls = response.stop_reason == "tool_use"

            return response, has_tool_calls, True

        except Exception as e:
            # Create mock response for error handling
            mock_response = type(
                "obj",
                (object,),
                {
                    "content": [
                        type(
                            "obj",
                            (object,),
                            {"text": f"Error in round {round_num}: {str(e)}"},
                        )()
                    ],
                    "stop_reason": "error",
                },
            )()

            return mock_response, False, False

    def _should_terminate(
        self,
        current_round: int,
        max_rounds: int,
        has_tool_calls: bool,
        execution_success: bool,
    ) -> tuple:
        """
        Determine if execution should terminate and why.

        Args:
            current_round: Current round number
            max_rounds: Maximum allowed rounds
            has_tool_calls: Whether response contains tool calls
            execution_success: Whether the round executed successfully

        Returns:
            Tuple of (should_terminate: bool, reason: str)
        """
        # Tool execution failed
        if not execution_success:
            return True, "tool_execution_failed"

        # No tool calls in response (natural completion)
        if not has_tool_calls:
            return True, "natural_completion"

        # Maximum rounds reached
        if current_round >= max_rounds:
            return True, "max_rounds_reached"

        # Continue execution
        return False, "continue"

    def _build_round_system_content(
        self, base_system_content: str, round_num: int
    ) -> str:
        """
        Build system content appropriate for the current round.

        Args:
            base_system_content: Base system prompt
            round_num: Current round number

        Returns:
            Round-specific system prompt
        """
        if round_num == 1:
            return (
                base_system_content
                + "\n\nThis is Round 1. Make your initial tool calls to gather foundational information."
            )
        elif round_num == 2:
            return (
                base_system_content
                + "\n\nThis is Round 2. Based on your previous tool results, make additional tool calls if needed to refine, compare, or expand your search. If you have sufficient information, provide your final answer."
            )
        else:
            return base_system_content
