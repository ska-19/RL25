import os
import sys
from pathlib import Path
import numpy as np

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

base_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / "experiments"))

from sumo_rl import SumoEnvironment
from my_dqn_agent import MyDQNAgent

def make_env(out_csv_name, seed):
    return SumoEnvironment(
        net_file=str(base_dir / "sumo-rl/sumo_rl/nets/big-intersection/big-intersection.net.xml"),
        single_agent=True,
        route_file=str(base_dir / "sumo-rl/sumo_rl/nets/big-intersection/routes.rou.xml"),
        out_csv_name=out_csv_name,
        use_gui=False,
        num_seconds=3600,
        yellow_time=4,
        min_green=5,
        max_green=50,
        sumo_seed=seed,
    )

def run_my(runs=2, timesteps=5000):
    out_dir = base_dir / "homeworks/hw1/outputs/my_dqn"
    out_dir.mkdir(parents=True, exist_ok=True)

    for run_id in range(1, runs + 1):
        seed = 100 + run_id
        out_prefix = str(out_dir / f"run{run_id}")
        env = make_env(out_csv_name=out_prefix, seed=seed)

        obs, _ = env.reset(seed=seed)
        state_dim = int(np.array(obs).shape[0])
        action_dim = int(env.action_space.n)

        agent = MyDQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=(64, 64),
            lr=1e-3,
            gamma=0.95,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            buffer_size=5000,
            batch_size=32,
            target_update_freq=100,
            use_double_dqn=True,
            use_prioritized_replay=False,
        )

        for t in range(timesteps):
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            agent.store(obs, action, reward, next_obs, done)

            if t % 2 == 0 and t > 100:
                agent.train()

            obs = next_obs
            if done:
                obs, _ = env.reset()

            if (t + 1) % 1000 == 0:
                print(f"Run {run_id}/{runs}, Step {t+1}/{timesteps}, Epsilon: {agent.epsilon:.3f}")

        env.close()
        print(f"Completed run {run_id}/{runs}")

if __name__ == "__main__":
    print("Training my DQN...")
    run_my()
