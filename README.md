# Werewolf Multi-Agent System

A multi-agent LLM system where Claude models play **Werewolf (Mafia)** autonomously — lying, detecting lies, and voting without any human input.

## Why this is interesting technically

- **Hidden state per agent** — each agent sees only what their role entitles them to. Werewolves share a private channel; the Seer accumulates secret inspection results; the Doctor knows who they last protected. One canonical `GameState`, filtered through `build_agent_context()`.
- **Deception and reasoning** — werewolf agents must lie convincingly and deflect suspicion during public discussion. Village agents must reason about who is inconsistent.
- **LangGraph orchestration** — game phases (night/day) are explicit graph nodes with conditional routing. The night phase sequences role-specific actions; the day phase runs public discussion and voting.
- **Tool calling for decisions** — every agent action (`speak`, `cast_vote`, `choose_victim`, `inspect_player`, `protect_player`) is a tool call. Agents can't take actions their role doesn't allow.
- **Measurable outcome** — village wins vs werewolf wins across many games, giving a concrete signal to tune agent prompts.

## Players (6-player game)

| Role | Count | Secret info | Night action |
|------|-------|-------------|--------------|
| Werewolf | 2 | Know each other's identity | Choose a victim |
| Seer | 1 | Accumulated inspection results | Inspect one player's role |
| Doctor | 1 | Who they protected last night | Protect one player |
| Villager | 2 | Public history only | None |

## Game flow (LangGraph nodes)

```
Night phase:
  werewolf_discuss → werewolf_kill  ┐
  seer_check                        ├→ resolve_night → announce_death
  doctor_protect                    ┘

Day phase:
  day_discussion → vote → check_win → [GAME OVER | next night]
```

## Stack

- Python 3.11+
- [LangGraph](https://github.com/langchain-ai/langgraph) — phase orchestration
- [Anthropic SDK](https://github.com/anthropic/anthropic-sdk-python) — `claude-haiku-4-5` for agent decisions
- No external services, no database — fully local

## Setup

```bash
git clone https://github.com/jurek1989/werewolf-agents
cd werewolf-agents
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python main.py
```

## Run multiple games for win-rate stats

```bash
python main.py --games 10
```

## Project structure

```
werewolf/
├── roles.py    # role definitions, team assignments, allowed tools
├── state.py    # GameState, build_agent_context() — hidden state enforcement
├── agent.py    # WerewolfAgent with tool-calling LLM decisions
├── graph.py    # LangGraph nodes and edges
└── game.py     # role assignment, game setup, run loop
main.py         # CLI entry point
```
