# Fetch Pick-and-Place reinforcement learning (simulation)

PyTorch TD3 experiments in Gymnasium Robotics' `FetchPickAndPlace-v4` simulator. The current `main.py` includes a twin critic, target networks, goal relabeling, observation normalization and deterministic evaluation during training. `baseline/` contains earlier variants; `src/agents.py` describes an earlier, differently shaped network and is not the checkpoint architecture used by the current trainer.

## Reproduction guidance

```bash
python -m venv .venv
# Activate the environment for your shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Install a compatible PyTorch/MuJoCo environment for simulator work; dependencies are not locked to a known historical environment. `main.py` launches a long training run and uses Weights & Biases; review the configuration and use offline logging if preferred before starting. No real robotic hardware is needed or used.

A lightweight regression branch fixes a training/evaluation mismatch: current training normalizes observation and goal, but the original evaluator fed raw features to the saved actor. New checkpoints include the exact observation mean and standard deviation alongside the actor weights. Old weights-only checkpoints cannot be reliably assessed without matching statistics; the evaluator rejects them unless explicitly told that the run used raw observations.

```bash
python evaluate.py --model-path models/<run>/actor_best.pth --episodes 10 --seed 0
# To inspect a run visually, use --mode human or --mode video.
```

Evaluation counts each episode once, reports success rate and mean return, and does not apply exploration noise. No new trained checkpoint, simulator result or benchmark claim is supplied. The metadata unit tests run without simulator access; full simulator verification remains required.

## Next experiment

Compare baseline TD3 against goal relabeling with fixed seeds, consistent training/evaluation normalization, a documented evaluation protocol and multiple independent runs. Report the distribution of success rates, not the single highest value. The checked-in relabeling uses the sampled transition's next achieved goal and is not a general episode-wise future-goal implementation. This repository is a research/learning experiment, not a deployable controller.
