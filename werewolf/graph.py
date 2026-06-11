"""
LangGraph graph definition for the Werewolf game.

Node responsibilities:
- Each node receives GameState, calls agents, mutates state, returns updated state.
- Routing is handled by conditional edges on check_win and phase transitions.

Node map (matches architecture diagram):
  init_game → werewolf_discuss → werewolf_kill ┐
                               → seer_check    ├→ resolve_night → announce_death
                               → doctor_protect┘
  → day_discussion → vote → check_win → [GAME OVER | back to werewolf_discuss]
"""

import random
from typing import Literal
from langgraph.graph import StateGraph, END
from werewolf.state import (
    GameState,
    NightResult,
    DayMessage,
    Vote,
    SeerReveal,
    WerewolfMessage,
)
from werewolf.roles import Role
from werewolf.agent import WerewolfAgent


# ---------------------------------------------------------------------------
# Agent registry — built once, reused across rounds
# ---------------------------------------------------------------------------

def build_agents(state: GameState) -> dict[str, WerewolfAgent]:
    return {
        p.name: WerewolfAgent(name=p.name, role=p.role)
        for p in state.players
    }


# ---------------------------------------------------------------------------
# Node: werewolf_discuss
# Werewolves share a private message before choosing their target.
# ---------------------------------------------------------------------------

def werewolf_discuss(state: GameState, agents: dict[str, WerewolfAgent]) -> GameState:
    wolves = [p for p in state.alive_players() if p.role == Role.WEREWOLF]

    for wolf in wolves:
        result = agents[wolf.name].decide(
            state,
            action_hint=(
                "It is night. Discuss privately with your fellow werewolf. "
                "Share your thoughts on who to eliminate tonight. "
                "Use the 'speak' tool — your message goes to the werewolf channel only."
            ),
            force_tool="speak",
        )
        msg = WerewolfMessage(
            speaker=wolf.name,
            content=result["tool_input"].get("message", ""),
            round_number=state.round_number,
        )
        state.werewolf_channel.append(msg)

    return state


# ---------------------------------------------------------------------------
# Node: werewolf_kill
# Lead werewolf (or only surviving one) picks the victim.
# ---------------------------------------------------------------------------

def werewolf_kill(state: GameState, agents: dict[str, WerewolfAgent]) -> GameState:
    wolves = [p for p in state.alive_players() if p.role == Role.WEREWOLF]
    if not wolves:
        return state

    # First alive werewolf makes the call
    lead_wolf = wolves[0]
    alive_non_wolves = [p.name for p in state.alive_villagers()]

    result = agents[lead_wolf.name].decide(
        state,
        action_hint=(
            f"It is night. Choose which villager to eliminate. "
            f"Alive targets: {', '.join(alive_non_wolves)}. "
            f"Use the 'choose_victim' tool."
        ),
        force_tool="choose_victim",
    )

    target = result["tool_input"]["target"]
    reasoning = result["tool_input"].get("reasoning", "")

    # Validate target is a real alive non-wolf player
    valid_targets = {p.name for p in state.alive_villagers()}
    if target not in valid_targets:
        # Fallback to random if model hallucinates a name
        target = random.choice(list(valid_targets))

    state.werewolf_target = target

    # Log reasoning to werewolf channel
    state.werewolf_channel.append(WerewolfMessage(
        speaker=lead_wolf.name,
        content=f"[DECISION] Targeting {target}. Reason: {reasoning}",
        round_number=state.round_number,
    ))

    return state


# ---------------------------------------------------------------------------
# Node: seer_check
# ---------------------------------------------------------------------------

def seer_check(state: GameState, agents: dict[str, WerewolfAgent]) -> GameState:
    seers = [p for p in state.alive_players() if p.role == Role.SEER]
    if not seers:
        return state

    seer = seers[0]
    # Seer shouldn't inspect dead players or themselves
    already_inspected = {r.inspected_player for r in state.seer_reveals}
    candidates = [
        p.name for p in state.alive_players()
        if p.name != seer.name and p.name not in already_inspected
    ]

    if not candidates:
        return state  # everyone has been inspected

    result = agents[seer.name].decide(
        state,
        action_hint=(
            f"It is night. Choose one player to inspect. "
            f"Available targets (not yet inspected): {', '.join(candidates)}. "
            f"Use the 'inspect_player' tool."
        ),
        force_tool="inspect_player",
    )

    target_name = result["tool_input"]["target"]

    # Fallback if model hallucinated a name not in candidates
    if target_name not in candidates:
        target_name = random.choice(candidates)

    target_player = state.get_player(target_name)
    state.seer_reveals.append(SeerReveal(
        round_number=state.round_number,
        inspected_player=target_name,
        revealed_role=target_player.role,
    ))
    state.seer_target = target_name

    return state


# ---------------------------------------------------------------------------
# Node: doctor_protect
# ---------------------------------------------------------------------------

def doctor_protect(state: GameState, agents: dict[str, WerewolfAgent]) -> GameState:
    doctors = [p for p in state.alive_players() if p.role == Role.DOCTOR]
    if not doctors:
        return state

    doctor = doctors[0]
    alive_names = [p.name for p in state.alive_players()]

    result = agents[doctor.name].decide(
        state,
        action_hint=(
            f"It is night. Choose one player to protect from werewolves. "
            f"You may protect yourself. Alive players: {', '.join(alive_names)}. "
            f"Use the 'protect_player' tool."
        ),
        force_tool="protect_player",
    )

    target = result["tool_input"]["target"]

    # Fallback if model hallucinated a name not in alive players
    if target not in alive_names:
        target = random.choice(alive_names)

    state.doctor_target = target

    return state


# ---------------------------------------------------------------------------
# Node: resolve_night
# Apply night actions and compute who died.
# ---------------------------------------------------------------------------

def resolve_night(state: GameState) -> GameState:
    result = NightResult(
        round_number=state.round_number,
        victim_chosen=state.werewolf_target,
        protected_player=state.doctor_target,
    )
    state.night_results.append(result)

    if result.actual_death:
        state.eliminate_player(result.actual_death)

    # Reset per-round night targets
    state.werewolf_target = None
    state.doctor_target = None
    state.seer_target = None
    state.phase = "day"

    return state


# ---------------------------------------------------------------------------
# Node: announce_death
# Public announcement — all agents are told what happened.
# ---------------------------------------------------------------------------

def announce_death(state: GameState) -> GameState:
    # Just state mutation — announcement is baked into build_agent_context()
    # via night_results history. No LLM call needed here.
    last_night = state.night_results[-1]
    if last_night.actual_death:
        print(f"\n[NIGHT {state.round_number}] {last_night.actual_death} was killed.")
    else:
        print(f"\n[NIGHT {state.round_number}] No one died. The Doctor saved someone!")
    return state


# ---------------------------------------------------------------------------
# Node: day_discussion
# Each alive player speaks in turn, 2 rounds of discussion.
# ---------------------------------------------------------------------------

DISCUSSION_ROUNDS = 2

def day_discussion(state: GameState, agents: dict[str, WerewolfAgent]) -> GameState:
    alive = state.alive_players()

    for turn in range(DISCUSSION_ROUNDS):
        for player in alive:
            if not player.is_alive:
                continue

            result = agents[player.name].decide(
                state,
                action_hint=(
                    f"Day {state.round_number}, discussion turn {turn + 1}. "
                    "Share your thoughts, suspicions, or arguments. "
                    "Use the 'speak' tool."
                ),
                force_tool="speak",
            )

            msg = DayMessage(
                speaker=player.name,
                content=result["tool_input"].get("message", ""),
                round_number=state.round_number,
                discussion_turn=turn + 1,
            )
            state.day_messages.append(msg)
            print(f"  [{player.name}]: {msg.content}")

    return state


# ---------------------------------------------------------------------------
# Node: vote
# Each alive player votes to eliminate someone.
# ---------------------------------------------------------------------------

def vote(state: GameState, agents: dict[str, WerewolfAgent]) -> GameState:
    alive = state.alive_players()
    alive_names = [p.name for p in alive]

    print(f"\n[VOTE] Round {state.round_number}")

    for player in alive:
        result = agents[player.name].decide(
            state,
            action_hint=(
                f"Time to vote. Choose one player to eliminate. "
                f"Alive players: {', '.join(alive_names)}. "
                f"You cannot vote for yourself. Use the 'cast_vote' tool."
            ),
            force_tool="cast_vote",
        )

        target = result["tool_input"]["target"]

        # Validate — can't vote for yourself or a dead player
        if target == player.name or target not in alive_names:
            # Pick most discussed player as fallback
            target = next(
                (n for n in alive_names if n != player.name),
                alive_names[0]
            )

        state.votes.append(Vote(
            voter=player.name,
            target=target,
            round_number=state.round_number,
        ))
        print(f"  {player.name} votes to eliminate {target}")

    # Tally and eliminate
    vote_counts = state.current_votes()
    eliminated = max(vote_counts, key=vote_counts.get)
    state.eliminate_player(eliminated)
    elim_player = state.get_player(eliminated)
    print(f"\n[ELIMINATED] {eliminated} ({elim_player.role.value}) is eliminated by vote.")

    return state


# ---------------------------------------------------------------------------
# Node: check_win
# Returns routing decision for the conditional edge.
# ---------------------------------------------------------------------------

def check_win(state: GameState) -> GameState:
    wolves = state.alive_werewolves()
    villagers = state.alive_villagers()

    if len(wolves) == 0:
        state.winner = "village"
        print("\n🏘️  VILLAGE WINS! All werewolves have been eliminated.")
    elif len(wolves) >= len(villagers):
        state.winner = "werewolf"
        print("\n🐺  WEREWOLVES WIN! They now control the village.")
    else:
        state.winner = None
        state.round_number += 1
        state.phase = "night"

    return state


def route_after_check(state: GameState) -> Literal["werewolf_discuss", "__end__"]:
    if state.winner is not None:
        return END
    return "werewolf_discuss"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(state: GameState):
    """
    Build and compile the LangGraph StateGraph.

    Note: agents dict is built once and passed via closure to node functions.
    This avoids rebuilding agents on every node call.
    """
    agents = build_agents(state)

    # Wrap nodes to inject agents
    def _werewolf_discuss(s): return werewolf_discuss(s, agents)
    def _werewolf_kill(s):    return werewolf_kill(s, agents)
    def _seer_check(s):       return seer_check(s, agents)
    def _doctor_protect(s):   return doctor_protect(s, agents)
    def _day_discussion(s):   return day_discussion(s, agents)
    def _vote(s):             return vote(s, agents)

    graph = StateGraph(GameState)

    graph.add_node("werewolf_discuss", _werewolf_discuss)
    graph.add_node("werewolf_kill",    _werewolf_kill)
    graph.add_node("seer_check",       _seer_check)
    graph.add_node("doctor_protect",   _doctor_protect)
    graph.add_node("resolve_night",    resolve_night)
    graph.add_node("announce_death",   announce_death)
    graph.add_node("day_discussion",   _day_discussion)
    graph.add_node("vote",             _vote)
    graph.add_node("check_win",        check_win)

    graph.set_entry_point("werewolf_discuss")

    graph.add_edge("werewolf_discuss", "werewolf_kill")
    graph.add_edge("werewolf_kill",    "seer_check")
    graph.add_edge("seer_check",       "doctor_protect")
    graph.add_edge("doctor_protect",   "resolve_night")
    graph.add_edge("resolve_night",    "announce_death")
    graph.add_edge("announce_death",   "day_discussion")
    graph.add_edge("day_discussion",   "vote")
    graph.add_edge("vote",             "check_win")

    graph.add_conditional_edges(
        "check_win",
        route_after_check,
        {"werewolf_discuss": "werewolf_discuss", END: END},
    )

    return graph.compile()
