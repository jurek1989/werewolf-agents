"""
Game orchestration: role assignment, game setup, run loop.
"""

import random
from werewolf.roles import Role
from werewolf.state import GameState, create_game_state
from werewolf.graph import build_graph

# Default 6-player composition
DEFAULT_ROLES = [
    Role.WEREWOLF,
    Role.WEREWOLF,
    Role.SEER,
    Role.DOCTOR,
    Role.VILLAGER,
    Role.VILLAGER,
]


def assign_roles(player_names: list[str], roles: list[Role] | None = None) -> GameState:
    """
    Shuffle roles and assign to players.
    Uses DEFAULT_ROLES if not specified.
    """
    if roles is None:
        roles = DEFAULT_ROLES.copy()

    assert len(player_names) == len(roles), (
        f"Need exactly {len(roles)} players, got {len(player_names)}"
    )

    shuffled = roles.copy()
    random.shuffle(shuffled)
    return create_game_state(player_names, shuffled)


def run_game(player_names: list[str], roles: list[Role] | None = None) -> GameState:
    """
    Run a full game to completion.

    Returns the final GameState with winner set.
    """
    state = assign_roles(player_names, roles)

    print("=" * 60)
    print("WEREWOLF — MULTI-AGENT LLM GAME")
    print("=" * 60)
    print(f"Players: {', '.join(player_names)}")
    print()

    graph = build_graph(state)

    # LangGraph invoke returns a dict when state is a dataclass — reconstruct
    final_state = GameState(**graph.invoke(state))

    print("\n" + "=" * 60)
    print(f"GAME OVER — Winner: {final_state.winner.upper()}")
    print("=" * 60)
    print("\nFinal roles revealed:")
    for p in final_state.players:
        status = "alive" if p.is_alive else "eliminated"
        print(f"  {p.name}: {p.role.value} ({status})")

    return final_state
