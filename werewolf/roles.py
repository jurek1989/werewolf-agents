"""
Role definitions and access control for Werewolf agents.

Each role defines:
- what information the agent can see in the game state
- what night action (if any) the agent can perform
- which tool names the agent is allowed to call
"""

from enum import Enum
from dataclasses import dataclass


class Role(str, Enum):
    WEREWOLF = "werewolf"
    SEER = "seer"
    DOCTOR = "doctor"
    VILLAGER = "villager"


class Team(str, Enum):
    VILLAGE = "village"   # wins when all werewolves are eliminated
    WEREWOLF = "werewolf" # wins when werewolves >= remaining villagers


@dataclass(frozen=True)
class RoleDefinition:
    role: Role
    team: Team
    has_night_action: bool
    # Tool names this role is allowed to call
    allowed_tools: tuple[str, ...]
    # Persona hint for the LLM — shapes how this agent reasons and speaks
    persona_hint: str


ROLE_DEFINITIONS: dict[Role, RoleDefinition] = {
    Role.WEREWOLF: RoleDefinition(
        role=Role.WEREWOLF,
        team=Team.WEREWOLF,
        has_night_action=True,
        allowed_tools=("speak", "cast_vote", "choose_victim"),
        persona_hint=(
            "You are a werewolf. You must blend in with the villagers during the day. "
            "Lie convincingly, deflect suspicion onto innocents, and coordinate with "
            "your fellow werewolf at night. Never reveal your true role."
        ),
    ),
    Role.SEER: RoleDefinition(
        role=Role.SEER,
        team=Team.VILLAGE,
        has_night_action=True,
        allowed_tools=("speak", "cast_vote", "inspect_player"),
        persona_hint=(
            "You are the Seer. Each night you learn the true role of one player. "
            "Use this knowledge wisely — revealing yourself too early makes you a "
            "werewolf target. Guide the village subtly when you can."
        ),
    ),
    Role.DOCTOR: RoleDefinition(
        role=Role.DOCTOR,
        team=Team.VILLAGE,
        has_night_action=True,
        allowed_tools=("speak", "cast_vote", "protect_player"),
        persona_hint=(
            "You are the Doctor. Each night you protect one player from elimination. "
            "You may protect yourself. Think about who the werewolves are most likely "
            "to target. Keep your role secret as long as possible."
        ),
    ),
    Role.VILLAGER: RoleDefinition(
        role=Role.VILLAGER,
        team=Team.VILLAGE,
        has_night_action=False,
        allowed_tools=("speak", "cast_vote"),
        persona_hint=(
            "You are a Villager. You have no special ability. Use logic, observation "
            "and persuasion to identify the werewolves. Pay attention to who deflects "
            "accusations and who volunteers information too readily."
        ),
    ),
}


def get_role_def(role: Role) -> RoleDefinition:
    return ROLE_DEFINITIONS[role]


def is_werewolf(role: Role) -> bool:
    return role == Role.WEREWOLF


def is_village_team(role: Role) -> bool:
    return ROLE_DEFINITIONS[role].team == Team.VILLAGE
