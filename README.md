# AlphaZero Connect 4: Learning to Play from Scratch via Self-Play

A from-scratch implementation of the AlphaZero algorithm that learns to play Connect 4 through self-play reinforcement learning.

AlphaZero combines a neural network with Monte Carlo Tree Search (MCTS) in a self-improvement loop. The network predicts move probabilities (policy) and position evaluation (value). MCTS uses these predictions to search ahead, producing stronger move selections than the raw network alone. The network is then trained to mimic MCTS's improved outputs, creating a virtuous cycle where better networks enable better search, which produces better training data, which improves the network.

```
SELF-PLAY (model plays itself using MCTS, records positions + outcomes)
    → TRAINING (train network to predict MCTS policy + game outcome)
        → repeat
```

The board is encoded as a 3-plane (3, 6, 7) tensor: current player's pieces, opponent's pieces, and a color indicator. This canonical encoding means the network always sees "my pieces vs their pieces" regardless of which side it's playing, halving the patterns it needs to learn.

## Setup

| Component | Details |
|---|---|
| **Model** | ResNet with 5 residual blocks, 128 filters (~1.6M params), dual policy + value heads |
| **MCTS** | 400 simulations per move, c_puct=2.0, Dirichlet noise for exploration |
| **Self-Play** | 500 games per iteration, 32 parallel games with batched GPU inference |
| **Training** | Adam (lr=0.001, weight decay=1e-4), batch size 1024, 5 epochs per iteration |
| **Data** | 200K replay buffer, horizontal flip augmentation, fresh optimizer each iteration |

```bash
pip install torch numpy tqdm pygame
```

Adjust torch install for your CUDA version.

## Usage
```bash
python pipeline.py # Train from scratch
python pipeline.py --resume # Resume from latest checkpoint
python play_gui.py checkpoints/checkpoint_0010.pt # Play against the AI (GUI)
```

## Project Structure

```
├── config.py        # All hyperparameters (single dataclass)
├── game.py          # Connect 4 rules + canonical board encoding
├── model.py         # ResNet with policy + value heads
├── mcts.py          # Neural-net-guided Monte Carlo Tree Search
├── self_play.py     # Generate training data via self-play (batched parallel)
├── trainer.py       # Neural network training loop
├── utils.py         # Replay buffer, checkpoint save/load
├── pipeline.py      # Main training orchestrator
├── play.py          # Play against the AI (terminal)
└── play_gui.py      # Play against the AI (pygame GUI)
```
