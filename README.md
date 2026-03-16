# Tekken 7 RL Agent

A reinforcement learning agent that learns to play Tekken 7 from scratch using PPO. It reads game state directly from memory, makes decisions ~10 times per second, and executes fighting game inputs through a virtual Xbox 360 controller.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![RL](https://img.shields.io/badge/RL-PPO-green)
![Framework](https://img.shields.io/badge/Framework-Stable%20Baselines%203-orange)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)

## How It Works

```
┌─────────────┐      ┌──────────────────┐      ┌──────────────┐      ┌───────────┐
│  Tekken 7   │─────>│  Memory Reader   │─────>│  Gymnasium   │─────>│    PPO    │
│  (Steam)    │      │  (RAM → State)   │      │  Environment │      │   Agent   │
│             │<─────│                  │      │  (obs/reward)│<─────│  (SB3)    │
└─────────────┘      └──────────────────┘      └──────────────┘      └───────────┘
       ^                                                                    │
       │              ┌──────────────────┐                                  │
       └──────────────│ Virtual Gamepad  │<─────────────────────────────────┘
                      │ (ViGEm / vgamepad)│         action
                      └──────────────────┘
```

**The loop:**
1. **Read** game memory to extract health, position, move state, and frame data for both players
2. **Observe** — convert raw state into a 40-dimensional feature vector
3. **Decide** — PPO policy network selects from 24+ discrete actions (punches, kicks, movement, combos)
4. **Act** — virtual gamepad executes the action as real controller input
5. **Learn** — reward signal based on damage dealt, blocking, and round outcomes

The agent trains in Practice Mode against a CPU opponent, making ~10 decisions per second at 60fps (`frame_skip=6`).

## Architecture

| Layer | Component | Description |
|-------|-----------|-------------|
| **Memory Reader** | `src/memory/` | Reads Tekken 7 process memory via Windows `ReadProcessMemory` API. Extracts player health, position, move IDs, frame data, and combo state through a pointer chain |
| **Input Injection** | `src/input/` | Virtual Xbox 360 controller via [ViGEm](https://github.com/nefarius/ViGEmBus). Supports 102+ macro actions mapped to Kazuya Mishima's moveset (EWGF, crouch dash, throws, strings) |
| **Gymnasium Env** | `src/env/` | Standard `gymnasium.Env` interface. Handles observation construction (40-dim vector), reward computation, and round/match flow management |
| **RL Training** | `src/training/` | Stable Baselines 3 PPO with MLP policy. YAML-driven config, TensorBoard logging, curriculum-style training phases |

## Key Design Decisions

- **RAM observations over pixels** — Reading memory gives precise numeric state (health to the decimal, exact frame data) with zero latency. Screen capture would add ~30ms per frame and lose precision
- **Macro actions** — Instead of raw button presses, the agent selects high-level moves (e.g., "electric wind god fist" = 4-frame input sequence). This dramatically reduces the exploration problem
- **Reward shaping with annealing** — Early training uses shaped rewards (blocking bonus, proximity bonus) that anneal toward sparse rewards (damage dealt) as training progresses
- **Side-aware input flipping** — Forward/back directions automatically swap when the player crosses to the other side, so the agent learns direction-agnostic strategies
- **Software combo detection** — Tracks consecutive hits within a time window to reward combo execution, since the game's internal combo counter isn't directly accessible

## Observation Space (40 dimensions)

| Features | Dimensions | Description |
|----------|-----------|-------------|
| Health | 2 | Player and opponent health ratios (0–1) |
| Distance | 1 | Normalized distance between players |
| Position | 4 | X/Z coordinates for both players |
| Move state | 8 | Binary flags: attacking, blocking, hit, airborne, crouching, etc. |
| Move info | 4 | Current move IDs and timers |
| Frame data | 2 | Recovery frames and frame advantage |
| Attack properties | 4 | Attack type, damage, hit level |
| Rage / Side | 3 | Rage activation flags, side indicator |
| Extra features | 12 | Combo counter, round wins, additional state |

## Reward Design

```
reward = health_delta + shaping_weight * (
    hit_damage_bonus * per_hit_damage
  + ko_bonus * knocked_out_opponent
  + round_win_bonus * won_round
  + block_bonus * successful_block
  + combo_hit_bonus * combo_hits
  + time_penalty * step_count
)
```

The `shaping_weight` starts at 1.0 and anneals to 0.0 over training, transitioning from dense reward signals to sparse game-outcome rewards.

## Project Structure

```
├── src/
│   ├── memory/              # Game state extraction via ReadProcessMemory
│   │   ├── game_reader.py   # Attaches to Tekken 7, reads player data
│   │   ├── player_state.py  # PlayerState & GameState dataclasses (37 fields)
│   │   ├── address_updater.py  # Memory address verification tool
│   │   └── addresses.ini    # Memory offsets config
│   │
│   ├── input/               # Virtual controller & action mapping
│   │   ├── gamepad.py       # ViGEm Xbox 360 controller wrapper
│   │   ├── action_map.py    # 102+ macro actions (Kazuya moveset)
│   │   └── keyboard.py      # Keyboard input fallback
│   │
│   ├── env/                 # Gymnasium environment
│   │   ├── tekken_env.py    # Main TekkenEnv (practice & arcade modes)
│   │   ├── observation.py   # 40-dim observation vector builder
│   │   ├── reward.py        # Configurable reward calculator
│   │   └── game_flow.py     # Round/match state machine
│   │
│   ├── training/            # RL training & inference
│   │   ├── train.py         # Training entry point (PPO + callbacks)
│   │   ├── play.py          # Watch the trained agent play
│   │   ├── callbacks.py     # Win rate tracking, checkpointing, reward annealing
│   │   └── evaluate.py      # Model evaluation
│   │
│   └── vision/              # CV-based health reading (alternative to memory)
│       └── health_reader.py # Screen-capture health bar detection
│
├── configs/                 # Training phase configs (YAML)
│   ├── phase1_basic.yaml    # Phase 1: Learn to hit (Practice Mode, 300k steps)
│   ├── phase2_curriculum.yaml  # Phase 2: Curriculum learning (1M steps)
│   ├── ppo12_framestack.yaml   # Frame stacking experiment
│   └── ppo12_recurrent.yaml    # LSTM/RecurrentPPO experiment
│
├── tests/                   # Unit & integration tests
├── results/                 # Training outputs (models, logs, videos)
└── requirements.txt
```

## Prerequisites

- **Windows 10/11** (memory reading requires Windows API)
- **Python 3.10+**
- **Tekken 7** on Steam
- **[ViGEm Bus Driver](https://github.com/nefarius/ViGEmBus/releases)** (required for virtual gamepad)
- **NVIDIA GPU + CUDA** (optional, recommended for faster training)

## Setup

```bash
# Clone the repo
git clone https://github.com/augustdua/Tekken7RL.git
cd Tekken7RL

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install PyTorch (with CUDA if you have an NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Verify memory reading

Start Tekken 7, enter Practice Mode, then:

```bash
python -m src.memory.address_updater --verify
```

### 2. Train the agent

```bash
# Phase 1: Basic training (learn to hit)
python -m src.training.train --config configs/phase1_basic.yaml

# Phase 2: Curriculum learning (damage-based reward)
python -m src.training.train --config configs/phase2_curriculum.yaml

# Resume from checkpoint
python -m src.training.train --config configs/phase2_curriculum.yaml --resume results/models/tekken_ppo_50000.zip
```

### 3. Monitor training

```bash
tensorboard --logdir results/logs
```

### 4. Watch the agent play

```bash
python -m src.training.play --model results/models/tekken_ppo_final.zip
```

### 5. Run tests

```bash
pytest tests/ -v -k "not Live"    # Unit tests (no game required)
pytest tests/ -v                   # All tests (requires Tekken 7 running)
```

## Training Phases

| Phase | Config | Steps | Reward Strategy | Goal |
|-------|--------|-------|-----------------|------|
| 1 | `phase1_basic.yaml` | 300K | Per-hit damage + block bonus | Learn to throw attacks and block |
| 2 | `phase2_curriculum.yaml` | 1M | Health delta + KO/round bonuses | Learn to win rounds, combo, adapt |

## Tech Stack

- **RL Framework:** [Stable Baselines 3](https://github.com/DLR-RM/stable-baselines3) (PPO, RecurrentPPO via sb3-contrib)
- **Environment:** [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
- **Deep Learning:** PyTorch (MLP policy, optional LSTM)
- **Game Interface:** Windows API (ctypes), [vgamepad](https://github.com/yannbouteiller/vgamepad) + ViGEm
- **Monitoring:** TensorBoard
- **CV Fallback:** OpenCV + mss (screen-capture health reading)

## Disclaimer

This project is for **offline/single-player use only** (Practice Mode, Arcade). Memory reading and input injection are never used in online or ranked modes. Built as a reinforcement learning research project.

## Acknowledgments

- Memory offset methodology inspired by [TekkenBot](https://github.com/WAZAAAAA0/TekkenBot)
- Built with [Stable Baselines 3](https://github.com/DLR-RM/stable-baselines3) and [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
