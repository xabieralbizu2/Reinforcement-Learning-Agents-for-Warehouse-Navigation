import os
import sys
import numpy as np

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback

from almacen_alu_v1_sarsa import WarehouseEnv

import torch.nn as nn
import matplotlib.pyplot as plt


# ===================== CONFIG =====================

def get_config():
    return {
        'num_episodes': 7000,
        'max_t': 200,
        'gamma': 0.95,
        'lr': 5e-4,
        'lr_init_mult': 0.1,
        'lr_final_mult': 0.01,
        'lr_warmup_fraction': 0.1,
        'buffer_size': 25000,
        'batch_size': 256,
        'tau': 0.3,
        'eps_start': 0.4,
        'eps_end': 0.05,
        'exploration_fraction': 0.6 ,
    }


def build_run_name(config):
    env_name = "justpick"
    run_name = (
        f"{env_name}_SB3"
        f"_nep{config['num_episodes']}"
        f"_eps{config['eps_start']}-to-{config['eps_end']}"
        f"_gamma{config['gamma']}"
        f"_lr{config['lr']}"
        f"_bs{config['batch_size']}"
        f"_tau{config['tau']}"
    )
    return run_name



# --- Scheduler con warmup + decaimiento para el learning rate ---

def make_lr_schedule(config):
    lr_peak = config['lr']
    lr_init = lr_peak * config.get('lr_init_mult', 0.1)
    lr_final = lr_peak * config.get('lr_final_mult', 0.01)
    warmup_frac = config.get('lr_warmup_fraction', 0.1)

    def lr_schedule(progress_remaining: float) -> float:
        frac = 1.0 - progress_remaining  # 0 al inicio, 1 al final

        if frac < warmup_frac:
            # warmup
            alpha = frac / max(warmup_frac, 1e-8)
            return lr_init + alpha * (lr_peak - lr_init)
        else:
            # decaimiento
            if warmup_frac < 1.0:
                alpha = (frac - warmup_frac) / max(1.0 - warmup_frac, 1e-8)
            else:
                alpha = 1.0
            return lr_peak + alpha * (lr_final - lr_peak)

    return lr_schedule


# ===================== EVALUACIÓN MANUAL =====================

def evaluate_sb3_dqn(model, env, n_episodes=50, max_t=200,
                     render=False, return_trajectories=False):
    returns = []
    successes = []
    lengths = []

    n_success = 0

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_return = 0.0
        success = 0
        steps = 0

        for t in range(max_t):
            action, _ = model.predict(obs, deterministic=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            steps += 1

            if render:
                env.render()

            if terminated or truncated:
                collision = next_obs[9] == 1.0

                if getattr(env, "just_pick", False):
                    # ENTORNO 1: éxito = ha cogido objeto (has_obj == 1) sin colisión
                    picked = next_obs[8] == 1.0
                    if terminated and picked and not collision:
                        success = 1
                else:
                    # ENTORNOS 2/3: éxito = ha entregado en zona (delivery == 1) sin colisión
                    delivery = next_obs[10] == 1.0
                    if terminated and delivery and not collision:
                        success = 1

                break

            obs = next_obs

        n_success += success
        returns.append(ep_return)
        successes.append(success)
        lengths.append(steps)

    mean_return = float(np.mean(returns))
    success_rate = n_success / n_episodes

    print(f"[EVAL] Return medio: {mean_return:.2f} | "
          f"Success rate: {100*success_rate:.1f}% ({n_success}/{n_episodes})")

    if return_trajectories:
        return mean_return, success_rate, returns, successes, lengths
    else:
        return mean_return, success_rate



# ===================== CALLBACK PARA TENSORBOARD =====================

class EvalWarehouseCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        n_eval_episodes=100,
        eval_freq=40_000,
        max_t=200,
        verbose=1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.max_t = max_t

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            mean_ret, success_rate = evaluate_sb3_dqn(
                self.model,
                self.eval_env,
                n_episodes=self.n_eval_episodes,
                max_t=self.max_t,
                render=False,
                return_trajectories=False,
            )

            self.logger.record("eval/mean_return", mean_ret)
            self.logger.record("eval/success_rate", success_rate)

            if self.verbose > 0:
                print(
                    f"[CALLBACK EVAL] t={self.num_timesteps} | "
                    f"mean_return={mean_ret:.2f} | success_rate={100*success_rate:.1f}%"
                )

        return True


# ===================== PLOTS DE EVALUACIÓN =====================

def plot_eval_curves(returns, successes, lengths, prefix="dqn_ent2_eval"):
    returns = np.array(returns, dtype=float)
    successes = np.array(successes, dtype=float)
    lengths = np.array(lengths, dtype=float)

    # 1) Recompensa por episodio
    plt.figure()
    plt.plot(returns)
    plt.xlabel("Episodio")
    plt.ylabel("Recompensa total")
    plt.title("DQN ent2 - Recompensa por episodio (evaluación)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}_returns.png")

    # 2) Success (0/1) por episodio
    plt.figure()
    plt.plot(successes)
    plt.xlabel("Episodio")
    plt.ylabel("Success (0/1)")
    plt.title("DQN ent2 - Success por episodio (evaluación)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}_success.png")

    # 3) Pasos por episodio
    plt.figure()
    plt.plot(lengths)
    plt.xlabel("Episodio")
    plt.ylabel("Pasos")
    plt.title("DQN ent2 - Pasos por episodio (evaluación)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}_steps.png")


# ===================== TRAIN =====================

def train_dqn():
    config = get_config()
    config['total_timesteps'] = config['num_episodes'] * config['max_t']

    base_env = WarehouseEnv(just_pick=False, random_objects=False)
    env = Monitor(base_env)

    run_name = build_run_name(config)

    log_dir = os.path.join("runs", run_name)
    os.makedirs(log_dir, exist_ok=True)
    print(f"TensorBoard log dir: {log_dir}")

    new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])

    policy_kwargs = dict(
        net_arch=[256, 256],
        activation_fn=nn.ReLU,
    )

    learning_rate_schedule = make_lr_schedule(config)

    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate_schedule,
        gamma=config['gamma'],
        batch_size=config['batch_size'],
        buffer_size=config['buffer_size'],
        tau=config['tau'],
        exploration_initial_eps=config['eps_start'],
        exploration_final_eps=config['eps_end'],
        exploration_fraction=config['exploration_fraction'],
        learning_starts=10_000,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=8_000,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=log_dir,
    )

    model.set_logger(new_logger)

    print("--- INICIANDO ENTRENAMIENTO CON DQN (Stable-Baselines3) ---")

    eval_env = WarehouseEnv(just_pick=False, random_objects=False)
    eval_callback = EvalWarehouseCallback(
        eval_env=eval_env,
        n_eval_episodes=100,
        eval_freq=40_000,
        max_t=config['max_t'],
        verbose=1,
    )

    model.learn(
        total_timesteps=config['total_timesteps'],
        log_interval=10,
        tb_log_name="DQN_warehouse_ent2",
        callback=eval_callback,
    )

    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", run_name + ".zip")
    model.save(model_path)
    print(f"\n--- ENTRENAMIENTO FINALIZADO ---")
    print(f"Modelo guardado en '{model_path}'")

    # evaluación rápida al final del training
    print("\n--- EVALUACIÓN RÁPIDA POST-TRAIN ---")
    env_eval = WarehouseEnv(just_pick=False, random_objects=False)
    evaluate_sb3_dqn(
        model,
        env_eval,
        n_episodes=100,
        max_t=config['max_t'],
        render=False
    )
    env_eval.close()


# ===================== EVAL (CARGANDO MODELO) =====================

def eval_dqn():
    config = get_config()
    run_name = build_run_name(config)
    model_path = os.path.join("models", run_name + ".zip")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No se ha encontrado el modelo en '{model_path}'. "
            f"Primero entrena con: python3 agente_dqn.py train"
        )

    print(f"Cargando modelo desde: {model_path}")

    env_eval = WarehouseEnv(just_pick=False, random_objects=False)
    model = DQN.load(model_path, env=env_eval)

    print("\n--- EVALUACIÓN (SOLO INFERENCIA, SIN ENTRENAR) ---")
    _, _, returns, successes, lengths = evaluate_sb3_dqn(
        model,
        env_eval,
        n_episodes=100,
        max_t=config['max_t'],
        render=False,
        return_trajectories=True,
    )
    env_eval.close()

    # Gráficas
    plot_eval_curves(returns, successes, lengths, prefix="dqn_ent2_eval")

    print("\nGráficas guardadas como:")
    print("  dqn_ent2_eval_returns.png")
    print("  dqn_ent2_eval_success.png")
    print("  dqn_ent2_eval_steps.png")


# ===================== MAIN =====================

if __name__ == "__main__":
    mode = "train"
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()

    if mode == "train":
        train_dqn()
    elif mode == "eval":
        eval_dqn()
    else:
        raise ValueError("Modo desconocido. Usa: python3 agente_dqn.py train  o  python3 agente_dqn.py eval")
