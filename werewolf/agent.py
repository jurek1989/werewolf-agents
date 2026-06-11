"""
WerewolfAgent: one LLM agent with a role, name, and tool-calling interface.

Each agent gets a filtered view of game state via build_agent_context()
and decides its action by calling one of its allowed tools.
"""

import json
import anthropic
from werewolf.roles import Role, get_role_def
from werewolf.state import GameState, build_agent_context

client = anthropic.Anthropic()
MODEL = "claude-haiku-4-5"

# ---------------------------------------------------------------------------
# Tool definitions (all possible tools — agent only sees its allowed subset)
# ---------------------------------------------------------------------------

ALL_TOOLS = [
    {
        "name": "speak",
        "description": (
            "Make a statement. During day discussion this is public to all players. "
            "During night werewolf discussion this goes to the private werewolf channel only. "
            "Use this to share information, cast suspicion, or defend yourself."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Your public statement to all players.",
                }
            },
            "required": ["message"],
        },
    },
    {
        "name": "cast_vote",
        "description": "Vote to eliminate a player during the day vote phase.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name of the player you want to eliminate.",
                }
            },
            "required": ["target"],
        },
    },
    {
        "name": "choose_victim",
        "description": (
            "WEREWOLF ONLY. Choose which player the werewolves will kill tonight."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name of the player to kill tonight.",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Brief reasoning for this choice (visible to fellow werewolves).",
                },
            },
            "required": ["target", "reasoning"],
        },
    },
    {
        "name": "inspect_player",
        "description": "SEER ONLY. Learn the true role of one player tonight.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name of the player to inspect.",
                }
            },
            "required": ["target"],
        },
    },
    {
        "name": "protect_player",
        "description": (
            "DOCTOR ONLY. Protect one player from werewolf elimination tonight. "
            "You may protect yourself."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name of the player to protect.",
                }
            },
            "required": ["target"],
        },
    },
]

TOOL_MAP = {t["name"]: t for t in ALL_TOOLS}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class WerewolfAgent:
    def __init__(self, name: str, role: Role) -> None:
        self.name = name
        self.role = role
        self.role_def = get_role_def(role)

    def _allowed_tools(self) -> list[dict]:
        return [TOOL_MAP[t] for t in self.role_def.allowed_tools if t in TOOL_MAP]

    def decide(
        self,
        state: GameState,
        action_hint: str,
        force_tool: str | None = None,
    ) -> dict:
        """
        Ask the LLM to decide on an action given current game state.

        Args:
            state: full game state (will be filtered by build_agent_context)
            action_hint: what we're asking the agent to do right now
                         e.g. "It is night. Choose your victim."
            force_tool: if set, the agent MUST call this specific tool
                        (used for night actions where we need a specific decision)

        Returns:
            dict with keys: tool_name, tool_input
        """
        context = build_agent_context(state, self.name)

        system_prompt = (
            "You are playing Werewolf (Mafia), a social deduction game. "
            "You will receive your role, the game state, and be asked to take an action. "
            "You MUST respond by calling exactly one tool. Do not explain yourself in text — "
            "act through the tool call only. Be strategic and stay in character at all times."
        )

        user_message = f"{context}\n\n=== ACTION REQUIRED ===\n{action_hint}"

        tools = self._allowed_tools()

        # If we need a specific tool, restrict to just that one
        if force_tool:
            tools = [t for t in tools if t["name"] == force_tool]

        response = client.messages.create(
            model=MODEL,
            max_tokens=512,
            system=system_prompt,
            tools=tools,
            tool_choice={"type": "any"},  # force a tool call
            messages=[{"role": "user", "content": user_message}],
        )

        # Extract tool use block
        tool_use = next(
            (block for block in response.content if block.type == "tool_use"),
            None,
        )

        if not tool_use:
            # Fallback — should not happen with tool_choice=any
            raise RuntimeError(f"Agent {self.name} did not call a tool. Response: {response}")

        return {
            "tool_name": tool_use.name,
            "tool_input": tool_use.input,
            "agent": self.name,
            "role": self.role.value,
        }
