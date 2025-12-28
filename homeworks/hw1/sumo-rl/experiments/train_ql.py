import os
import sys
from pathlib import Path

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

base_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / "experiments"))

from sumo_rl import SumoEnvironment
from sumo_rl.agents import QLAgent
from sumo_rl.exploration import EpsilonGreedy
from my_ql_agent import MyQLAgent

def run(agent_type, runs=2, episodes=10):
    env = SumoEnvironment(
        net_file=str(base_dir / "sumo-rl/sumo_rl/nets/4x4-Lucas/4x4.net.xml"),
        route_file=str(base_dir / "sumo-rl/sumo_rl/nets/4x4-Lucas/4x4c1c2c1c2.rou.xml"),
        use_gui=False,
        num_seconds=20000,
        min_green=5,
        delta_time=5,
    )

    out_dir = base_dir / "homeworks/hw1/outputs" / agent_type
    out_dir.mkdir(parents=True, exist_ok=True)

    for run_id in range(1, runs + 1):
        initial_states = env.reset(seed=run_id)

        if agent_type == "baseline":
            agents = {
                ts: QLAgent(
                    starting_state=env.encode(initial_states[ts], ts),
                    state_space=env.observation_space,
                    action_space=env.action_space,
                    alpha=0.1,
                    gamma=0.95,
                    exploration_strategy=EpsilonGreedy(initial_epsilon=0.5, min_epsilon=0.01, decay=0.9995),
                )
                for ts in env.ts_ids
            }
        else:
            agents = {
                ts: MyQLAgent(
                    starting_state=env.encode(initial_states[ts], ts),
                    state_space=env.observation_space,
                    action_space=env.action_space,
                    alpha=0.1,
                    gamma=0.95,
                    epsilon=0.5,
                    epsilon_decay=0.9995,
                    min_epsilon=0.01,
                )
                for ts in env.ts_ids
            }

        env.save_csv(str(out_dir / f"run{run_id}"), run_id)

        for ep in range(1, episodes + 1):
            if ep != 1:
                initial_states = env.reset(seed=run_id * 10000 + ep)
                for ts in initial_states.keys():
                    agents[ts].state = env.encode(initial_states[ts], ts)

            done = {"__all__": False}
            while not done["__all__"]:
                actions = {ts: agents[ts].act() for ts in agents.keys()}
                s, r, done, _ = env.step(action=actions)
                for agent_id in s.keys():
                    agents[agent_id].learn(
                        next_state=env.encode(s[agent_id], agent_id),
                        reward=r[agent_id],
                        done=done[agent_id] if agent_id in done else False,
                    )

            print(f"{agent_type} Run {run_id}/{runs}, Episode {ep}/{episodes}")

        env.save_csv(str(out_dir / f"run{run_id}"), run_id)
    env.close()

if __name__ == "__main__":
    print("Training baseline Q-learning...")
    run("baseline")
    print("\nTraining my Q-learning...")
    run("my")
