# Smart Manhole Choke Early Alert System using Reinforcement Learning

This project simulates a drainage monitoring system where a Deep Q-Network (DQN) learns how to reduce manhole blockage and overflow risk by selecting timely actions such as alerts, scheduled cleaning, and emergency intervention.

## Features

- Custom `Gymnasium` environment named `ManholeEnv`
- Deep Q-Network agent implemented with `PyTorch`
- Replay buffer, epsilon-greedy exploration, and target network updates
- Multiple manholes in a single environment state
- Budget constraint for cleaning and emergency actions
- Reward plotting with `matplotlib`
- Model checkpoint and training metrics export

## Project Structure

```text
manhole/
|-- agent/
|   |-- __init__.py
|   `-- dqn_agent.py
|-- env/
|   |-- __init__.py
|   `-- manhole_env.py
|-- utils/
|   |-- __init__.py
|   `-- visualization.py
|-- checkpoints/
|-- outputs/
|-- config.py
|-- train.py
|-- requirements.txt
`-- README.md
```

## Environment Design

Each manhole contributes the following normalized features:

- `water_level`
- `flow_rate`
- `gas_level`
- `rainfall_intensity`
- `blockage_history`

The final observation also includes:

- remaining maintenance budget
- episode time progress

By default, the environment simulates **3 manholes** at once.

### Action Space

For a single manhole the original action mapping is:

- `0` = Do nothing
- `1` = Send alert
- `2` = Schedule cleaning
- `3` = Emergency action

To support multiple manholes, the environment expands the action space to:

- `0` = Do nothing
- `1..3` = Actions for manhole 0
- `4..6` = Actions for manhole 1
- `7..9` = Actions for manhole 2

Within each manhole block:

- first action = send alert
- second action = schedule cleaning
- third action = emergency action

### Transition Logic

The simulator models:

- rising water levels during rainfall
- lower flow rate increasing blockage risk
- dangerous gas buildup under stagnant conditions
- blockage history worsening gradually over time
- action effects that reduce risk but consume limited budget

### Reward Design

- `+15` for successful preventive maintenance before overflow
- `+10` for an early alert on risky conditions
- `-10` when overflow occurs
- `-5` for unnecessary maintenance or invalid budget usage
- `+5` for cost-efficient action choices

### Episode Termination

An episode ends when:

- overflow happens in any manhole
- maximum steps are reached

## Installation

Create a virtual environment if you want isolation, then install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python train.py
```

After training, the project will generate:

- a trained model in `checkpoints/dqn_manhole.pth`
- a reward plot in `outputs/training_rewards.png`
- per-episode metrics in `outputs/training_metrics.csv`

## Example Console Output

```text
Episode 001 | Scenario: risky      | Reward:   19.00 | Avg(1):   19.00 | Epsilon: 0.995 | Budget left: 5
Episode 010 | Scenario: normal     | Reward:   46.00 | Avg(10):  22.10 | Epsilon: 0.951 | Budget left: 2
Episode 020 | Scenario: heavy_rain | Reward:   54.00 | Avg(10):  29.60 | Epsilon: 0.905 | Budget left: 1

Training finished. Model saved to: checkpoints/dqn_manhole.pth
Reward plot saved to: outputs/training_rewards.png
Metrics saved to: outputs/training_metrics.csv
Average evaluation reward across 5 episodes: 41.80
```

The exact numbers will vary because training depends on stochastic exploration and randomized environment initialization.

## Notes

- `config.py` contains the main training and environment settings.
- The environment uses normalized values throughout the observation space.
- You can increase `episodes` in `config.py` to improve policy quality.
