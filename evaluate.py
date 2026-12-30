import argparse
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.checkpoint_io import checkpoint_stats, normalize_observation

gym.register_envs(gymnasium_robotics)


class Actor(nn.Module):
    """Same architecture as the active trainer in main.py."""

    def __init__(self, obs_dim, act_dim, max_action):
        super().__init__()
        self.max_action = max_action
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, act_dim)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        return self.max_action * torch.tanh(self.fc3(x))


def run_evaluation(model_path, mode, num_episodes=10, seed=0, legacy_unnormalized=False):
    """Evaluate saved weights in FetchPickAndPlace simulation only."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint is missing: {path}")
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    render_mode = {"video": "rgb_array", "human": "human", "headless": None}[mode]
    env = gym.make("FetchPickAndPlace-v4", render_mode=render_mode)
    try:
        if mode == "video":
            folder = Path("videos") / (path.parent.name or "latest_run")
            env = gym.wrappers.RecordVideo(env, video_folder=str(folder), episode_trigger=lambda _: True)

        # Use the environment metadata so loading weights does not require a reset.
        spaces = env.observation_space
        obs_dim = spaces["observation"].shape[0] + spaces["desired_goal"].shape[0]
        act_dim = env.action_space.shape[0]
        max_action = env.action_space.high[0]
        # Load tensor/primitive data only from a locally trusted checkpoint.
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state, mean, std = checkpoint_stats(
            payload, obs_dim, legacy_unnormalized=legacy_unnormalized
        )
        actor = Actor(obs_dim, act_dim, max_action).to(device)
        actor.load_state_dict(state)
        actor.eval()

        successes, returns = [], []
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=seed + ep)
            done, success, ep_reward = False, False, 0.0
            while not done:
                obs_input = np.concatenate([obs["observation"], obs["desired_goal"]])
                obs_input = normalize_observation(obs_input, mean, std)
                obs_tensor = torch.as_tensor(obs_input, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    action = actor(obs_tensor).squeeze(0).cpu().numpy()
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                success = success or bool(info.get("is_success", False))
                done = terminated or truncated
            successes.append(success)
            returns.append(ep_reward)
            print(f"Episode {ep + 1}: success={success}, return={ep_reward:.3f}")

        success_rate = float(np.mean(successes))
        mean_return = float(np.mean(returns))
        print(f"Evaluation: {num_episodes} episodes, success rate={success_rate:.3f}, mean return={mean_return:.3f}")
        return {"episodes": num_episodes, "success_rate": success_rate, "mean_return": mean_return}
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FetchPickAndPlace simulation.")
    parser.add_argument("--model-path", required=True, help="Path to trusted actor checkpoint.")
    parser.add_argument("--mode", default="headless", choices=["human", "video", "headless"])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--legacy-unnormalized", action="store_true",
                        help="Only use for checkpoints from runs known to use raw observations.")
    args = parser.parse_args()
    run_evaluation(args.model_path, args.mode, args.episodes, args.seed, args.legacy_unnormalized)
