# Reinforcement Learning — Navigation and Warehouse Operation

This project trains reinforcement learning agents using **function approximation** across a set of environments of increasing complexity, starting from a simple navigation task and building up to full pick-and-deliver operation in a warehouse with randomly placed objects.

Two families of methods are covered:

- **Semi-gradient SARSA with linear function approximation and tile coding**, for the navigation environment and the simplest warehouse variant.
- **DQN (Deep Q-Network)** with *Stable-Baselines3*, for the three warehouse environment variants.

## Environments

### Navigation (`entorno_navegacion.py`)
A 10×10 m square arena with three vertical obstacles. The agent starts from a random position and must reach the target zone while avoiding collisions with the perimeter walls or the obstacles. The action space is discrete (up, down, left, right) and each action moves the agent 0.25 m. An episode ends successfully when the agent reaches the target zone, and with failure on collision.

### Warehouse (`almacen_alu_v1_sarsa.py`, `WarehouseEnv` class)
Same arena, where the obstacles are now shelves holding objects. The behaviour is configured through two constructor arguments:

| Environment | `random_objects` | Mode | Goal |
|-------------|------------------|------|------|
| Environment 1 | `False` | pick only | Approach an object and pick it up |
| Environment 2 | `False` | pick + deliver | Pick up an object and deliver it to the delivery zone |
| Environment 3 | `True`  | pick + deliver | Same as 2, but objects are randomly placed each episode |

> Note: in the code the "pick only" variant is controlled with `just_pick=True`; delivery is enabled with `just_pick=False`.

The observation is an 11-component vector containing the agent's position, the positions of the three objects, and three binary flags (`agent_has_object`, `collision`, `delivery`).

## Repository structure

```
.
├── entorno_navegacion.py            # Gymnasium navigation environment
├── almacen_alu_v1_sarsa.py          # Gymnasium WarehouseEnv environment
├── representacion.py                # FeedbackConstruction: feature engineering (tile coding)
├── tiles3.py                        # R. Sutton's tile coding implementation
│
├── agente_sarsa_navegacion.py       # Linear SARSA agent — navigation
├── agente_sarsa_entorno1.py         # Linear SARSA agent — warehouse environment 1
│
├── agente_dqn_entorno1.py           # DQN agent (SB3) — warehouse environment 1
├── agente_dqn_entorno2.py           # DQN agent (SB3) — warehouse environment 2
├── agente_dqn_entorno3.py           # DQN agent (SB3) — warehouse environment 3
│
├── models/                          # Trained models (.npz for SARSA, .zip for DQN)
├── imagenes/                        # Training and evaluation plots per environment
└── manual_uso.txt                   # Commands and hyperparameters for each model
```

## Requirements

- Python 3
- `gymnasium`
- `numpy`
- `matplotlib`
- `stable-baselines3` and `torch` (only for the DQN agents)

Installation:

```bash
pip install gymnasium numpy matplotlib stable-baselines3 torch
```

> To view the graphical environment renders over a remote connection, an X server (e.g. MobaXterm) is recommended.

## Usage

Each agent script accepts the `eval` mode (load and evaluate the saved model) or `train` mode (train from scratch). If `eval` is not passed, the script trains.

```bash
# Navigation (SARSA)
python3 agente_sarsa_navegacion.py eval

# Warehouse environment 1 (SARSA)
python3 agente_sarsa_entorno1.py eval

# Warehouse environment 1 (DQN)
python3 agente_dqn_entorno1.py eval

# Warehouse environment 2 (DQN)
python3 agente_dqn_entorno2.py eval

# Warehouse environment 3 (DQN)
python3 agente_dqn_entorno3.py eval
```

To train, replace `eval` with `train` (or run the script with no arguments).

## Trained models

| Script | Model in `models/` |
|--------|--------------------|
| `agente_sarsa_navegacion.py` | `agente_definitivo_navegacion.npz` |
| `agente_sarsa_entorno1.py` | `agente_definitivo_ent1.npz` |
| `agente_dqn_entorno1.py` | `justpick_SB3_nep3000_eps0.4-to-0.05_gamma0.94_lr0.0005_bs256_tau0.3.zip` |
| `agente_dqn_entorno2.py` | `justpick_SB3_nep7000_eps0.4-to-0.05_gamma0.95_lr0.0005_bs256_tau0.3.zip` |
| `agente_dqn_entorno3.py` | `justpick_SB3_nep6000_eps0.4-to-0.05_gamma0.94_lr0.0005_bs256_tau0.3.zip` |

### SARSA agent configuration (linear approximation + tile coding)

| | Navigation | Warehouse env 1 |
|---|---|---|
| Learning rate (α) | 0.01 | 0.02 |
| Discount factor (γ) | 0.995 | 0.99 |
| Initial epsilon | 0.8 | 0.5 |
| Episodes | 30,000 | 35,000 |

The exploration strategy keeps an initial ε for a fraction of training and then decays it exponentially down to a minimum, so the policy converges toward a near-deterministic policy by the end.

### DQN agent configuration (Stable-Baselines3, `MlpPolicy`)

Shared parameters: Q-network with 2 hidden layers of 256 neurons (ReLU), replay buffer of 25,000 transitions, batch size 256, τ = 0.3 (soft update), 200 max steps per episode, learning-rate scheduler with a 10% warmup (from 0.1·lr to lr) and linear decay down to 0.01·lr. ε-greedy exploration from 0.4 to 0.05 with `exploration_fraction = 0.6`. `learning_starts = 10000`, `train_freq = 4`, `gradient_steps = 1`, `target_update_interval = 8000`.

| | Environment 1 | Environment 2 | Environment 3 |
|---|---|---|---|
| Episodes | 3,000 | 7,000 | 6,000 |
| Total steps | 600,000 | 1,400,000 | 1,200,000 |
| Gamma | 0.94 | 0.95 | 0.94 |
| `just_pick` | `True` | `False` | `False` |
| `random_objects` | `False` | `False` | `True` |

## Key components

- **`representacion.py` — `FeedbackConstruction`**: gateway between the environment and the agent. It converts the raw observation into a Markov signal via tile coding, returning a feature vector (one-hot of active tiles) compatible with linear approximation `q = w · x`. The tilings are shifted with an offset of 3 on the x-axis and 1 on the y-axis to avoid artifacts in the agent's influence area.
- **`tiles3.py`**: Richard Sutton's efficient tile coding implementation.
- **SARSA agents**: ε-greedy policy, one weight vector per action, semi-gradient update using the TD error.

## References

- Sutton & Barto, *Reinforcement Learning: An Introduction* — section 9.5.4 (tile coding) and the *semi-gradient SARSA* pseudocode (p. 244).
- R. Sutton's tile coding: http://incompleteideas.net/tiles/tiles3.html
