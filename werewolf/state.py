"""
GameState and per-agent context builder.

This is the most important file in the project.
The key idea: there is one canonical GameState (the ground truth),
but each agent sees a different filtered view of it via build_agent_context().

Hidden state is enforced here — nowhere else.
"""

from dataclasses import dataclass, field
from typing import Optional
from werewolf.roles import Role, get_role_def, is_werewolf


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------

@dataclass
class Player:
    name: str
    role: Role
    is_alive: bool = True
    # Index used as stable identifier throughout the game
    player_id: int = 0


@dataclass
class NightResult:
    """What happened during one night phase."""
    round_number: int
    victim_chosen: Optional[str]       # name chosen by werewolves
    protected_player: Optional[str]    # name chosen by doctor
    # Derived: who actually died (None if doctor saved the victim)
    actual_death: Optional[str] = None

    def __post_init__(self) -> None:
        if self.victim_chosen and self.victim_chosen == self.protected_player:
            self.actual_death = None   # doctor saved them
        else:
            self.actual_death = self.victim_chosen


@dataclass
class DayMessage:
    """One public statement made during day discussion."""
    speaker: str
    content: str
    round_number: int
    discussion_turn: int


@dataclass
class Vote:
    voter: str
    target: str
    round_number: int


@dataclass
class SeerReveal:
    """What the seer learned from an inspection."""
    round_number: int
    inspected_player: str
    revealed_role: Role


@dataclass
class WerewolfMessage:
    """Private werewolf channel message — invisible to non-werewolves."""
    speaker: str
    content: str
    round_number: int


@dataclass
class GameState:
    """
    The canonical ground truth of the game.

    Never pass this directly to agents — always call build_agent_context()
    to produce a filtered view appropriate for each role.
    """
    players: list[Player] = field(default_factory=list)
    round_number: int = 0
    phase: str = "night"               # "night" | "day"

    # Night phase state (per round)
    werewolf_target: Optional[str] = None
    doctor_target: Optional[str] = None
    seer_target: Optional[str] = None

    # History (grows across rounds)
    night_results: list[NightResult] = field(default_factory=list)
    day_messages: list[DayMessage] = field(default_factory=list)
    votes: list[Vote] = field(default_factory=list)
    seer_reveals: list[SeerReveal] = field(default_factory=list)

    # Private werewolf channel — only visible to werewolf agents
    werewolf_channel: list[WerewolfMessage] = field(default_factory=list)

    # Game outcome
    winner: Optional[str] = None       # "village" | "werewolf" | None

    # ---------------------------------------------------------------------------
    # Convenience helpers
    # ---------------------------------------------------------------------------

    def alive_players(self) -> list[Player]:
        return [p for p in self.players if p.is_alive]

    def get_player(self, name: str) -> Optional[Player]:
        return next((p for p in self.players if p.name == name), None)

    def alive_werewolves(self) -> list[Player]:
        return [p for p in self.alive_players() if p.role == Role.WEREWOLF]

    def alive_villagers(self) -> list[Player]:
        return [p for p in self.alive_players() if p.role != Role.WEREWOLF]

    def eliminate_player(self, name: str) -> None:
        player = self.get_player(name)
        if player:
            player.is_alive = False

    def current_votes(self) -> dict[str, int]:
        """Vote counts for the current round."""
        round_votes = [v for v in self.votes if v.round_number == self.round_number]
        counts: dict[str, int] = {}
        for v in round_votes:
            counts[v.target] = counts.get(v.target, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Per-agent context builder — THIS is where hidden state is enforced
# ---------------------------------------------------------------------------

def build_agent_context(state: GameState, agent_name: str) -> str:
    """
    Build a prompt context string for a specific agent.

    Each agent sees only what their role entitles them to see:
    - All agents: public game history, alive players (names only), votes
    - Werewolves only: the werewolf private channel, each other's identities
    - Seer only: their accumulated inspection results
    - Doctor only: who they protected last round
    """
    player = state.get_player(agent_name)
    if not player:
        raise ValueError(f"Player '{agent_name}' not found in game state")

    role_def = get_role_def(player.role)
    lines: list[str] = []

    # --- Identity ---
    lines.append(f"=== YOUR IDENTITY ===")
    lines.append(f"Your name: {agent_name}")
    lines.append(f"Your role: {player.role.value.upper()}")
    lines.append(f"Your goal: {role_def.persona_hint}")
    lines.append("")

    # --- Game state visible to all ---
    lines.append(f"=== GAME STATE (Round {state.round_number}) ===")
    alive_names = [p.name for p in state.alive_players()]
    lines.append(f"Alive players ({len(alive_names)}): {', '.join(alive_names)}")

    # Eliminated players and known info about them
    dead_players = [p for p in state.players if not p.is_alive]
    if dead_players:
        dead_info = []
        for p in dead_players:
            # Roles of dead players become public knowledge after elimination
            dead_info.append(f"{p.name} ({p.role.value})")
        lines.append(f"Eliminated: {', '.join(dead_info)}")
    lines.append("")

    # --- Public night results history ---
    if state.night_results:
        lines.append("=== NIGHT HISTORY ===")
        for result in state.night_results:
            if result.actual_death:
                lines.append(f"Night {result.round_number}: {result.actual_death} was killed.")
            else:
                lines.append(
                    f"Night {result.round_number}: No one died "
                    f"(the Doctor saved someone)."
                )
        lines.append("")

    # --- Public day discussion history ---
    if state.day_messages:
        lines.append("=== DISCUSSION HISTORY ===")
        for msg in state.day_messages:
            prefix = f"[Round {msg.round_number}, Turn {msg.discussion_turn}]"
            lines.append(f"{prefix} {msg.speaker}: {msg.content}")
        lines.append("")

    # --- Vote history ---
    past_eliminations = [v for v in state.votes if v.round_number < state.round_number]
    if past_eliminations:
        lines.append("=== PAST VOTES ===")
        for v in past_eliminations:
            lines.append(f"Round {v.round_number}: {v.voter} voted to eliminate {v.target}")
        lines.append("")

    # --- ROLE-SPECIFIC HIDDEN INFORMATION ---

    if is_werewolf(player.role):
        lines.append("=== WEREWOLF INFORMATION (SECRET) ===")
        fellow_wolves = [
            p.name for p in state.players
            if is_werewolf(p.role) and p.name != agent_name
        ]
        if fellow_wolves:
            lines.append(f"Your fellow werewolf(ves): {', '.join(fellow_wolves)}")
        else:
            lines.append("You are the last werewolf.")

        if state.werewolf_channel:
            lines.append("\nPrivate werewolf channel:")
            for msg in state.werewolf_channel:
                if msg.round_number >= state.round_number - 1:  # show recent rounds
                    lines.append(f"  [{msg.speaker}]: {msg.content}")
        lines.append("")

    elif player.role == Role.SEER:
        seer_history = [
            r for r in state.seer_reveals
            if r.round_number <= state.round_number
        ]
        if seer_history:
            lines.append("=== SEER KNOWLEDGE (SECRET) ===")
            for reveal in seer_history:
                lines.append(
                    f"Night {reveal.round_number}: You inspected {reveal.inspected_player} "
                    f"— they are a {reveal.revealed_role.value.upper()}."
                )
            lines.append("")

    elif player.role == Role.DOCTOR:
        if state.night_results:
            last_night = state.night_results[-1]
            lines.append("=== DOCTOR INFORMATION (SECRET) ===")
            lines.append(
                f"Last night you protected: "
                f"{last_night.protected_player or 'no one yet this round'}"
            )
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# State factory
# ---------------------------------------------------------------------------

def create_game_state(player_names: list[str], roles: list[Role]) -> GameState:
    """
    Create initial GameState from a list of player names and their assigned roles.
    Order must match: player_names[i] gets roles[i].
    """
    assert len(player_names) == len(roles), "player count must match role count"
    players = [
        Player(name=name, role=role, is_alive=True, player_id=i)
        for i, (name, role) in enumerate(zip(player_names, roles))
    ]
    return GameState(players=players, round_number=1, phase="night")
