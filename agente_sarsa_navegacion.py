import sys
import numpy as np
from entorno_navegacion import Navegacion
from representacion import FeedbackConstruction
from almacen_alu_v1_sarsa import WarehouseEnv
import matplotlib.pyplot as plt


class SarsaAgent:
    def __init__(self, env, feedback, learning_rate=0.5, discount_factor=0.9, epsilon=0.5):
        self.env = env
        self.feedback = feedback
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.num_actions = env.action_space.n
        self.feature_size = feedback.iht.size  # tamaño vector de características

        self.weights = [np.zeros(self.feature_size) for _ in range(self.num_actions)]

        self.returns_history = []
        self.length_history = []
        self.success_history = []
        self.epsilon_history = []

    def get_action(self, state, epsilon=None):
        if epsilon is None:
            epsilon = self.epsilon
        if np.random.random() < epsilon:
            return self.env.action_space.sample()
        else:
            q_values = self.get_q_values(state)
            return np.argmax(q_values)

    def get_q_values(self, state):
        features = self.feedback.process_observation(state)
        q_values = np.zeros(self.num_actions)
        for action in range(self.num_actions):
            q_values[action] = np.dot(self.weights[action], features)
        return q_values
    
    def update(self, state, action, reward, next_state, next_action, terminated):
        features = self.feedback.process_observation(state)
        q_current = self.get_q_values(state)[action]

        if terminated:
            td_error = reward - q_current
        else:
            q_next = self.get_q_values(next_state)[next_action]
            td_error = reward + self.discount_factor * q_next - q_current

        self.weights[action] += self.learning_rate * td_error * features
        
    def train(self, num_episodes):
        """
        Entrena, pero NO genera gráficas ni evalúa al final.
        """
        epsilon = self.epsilon

        decay_start = 0.3
        decay_rate = 0.999
        min_epsilon = 0.05

        for episode in range(num_episodes):
            state, _ = self.env.reset()

            if episode >= num_episodes * decay_start:
                epsilon *= decay_rate
                epsilon = max(min_epsilon, epsilon)

            action = self.get_action(state, epsilon)
            n_steps = 0
            total_return = 0.0

            while True:
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                total_return += reward
                next_action = self.get_action(next_state, epsilon)
                self.update(state, action, reward, next_state, next_action, terminated)
                state = next_state
                action = next_action
                n_steps += 1

                if terminated or truncated:
                    break

            self.returns_history.append(total_return)
            self.length_history.append(n_steps)
            success = 1 if reward > 0 else 0
            self.success_history.append(success)
            self.epsilon_history.append(epsilon)

            if episode % 1000 == 0:
                print(f"Episode {episode}, Return: {total_return:.2f}, Epsilon: {epsilon:.3f}")

        if self.success_history:
            success_rate = np.mean(self.success_history)
            print(f"\nPorcentaje de éxito medio en entrenamiento: {success_rate*100:.2f}%")

    def _is_success(self, done, next_state, reward):
        if not done:
            return 0

        if hasattr(self.env, "just_pick"):
            if getattr(self.env, "just_pick", False):
                return 1 if len(next_state) > 8 and next_state[8] > 0.5 else 0
            else:
                return 1 if len(next_state) > 10 and next_state[10] > 0.5 else 0

        if len(next_state) > 3:
            return 1 if next_state[3] > 0.5 else 0

        return 1 if reward > 0 else 0
    
    def evaluate(self, num_episodes):
        """
        Evaluación (política greedy) y devolvemos:
          - avg_return
          - success_rate
          - eval_returns: recompensa por episodio
          - eval_successes: 0/1 por episodio
          - eval_lengths: nº de pasos por episodio
        """
        eval_returns = []
        eval_successes = []
        eval_lengths = []

        total_successes = 0

        for episode in range(num_episodes):
            state, _ = self.env.reset()
            total_return = 0.0
            n_steps = 0

            while True:
                action = self.get_action(state, epsilon=0.0)  # greedy
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                total_return += reward
                n_steps += 1

                done = terminated or truncated
                if done:
                    s = self._is_success(done, next_state, reward)
                    eval_successes.append(s)
                    total_successes += s
                    break

                state = next_state

            eval_returns.append(total_return)
            eval_lengths.append(n_steps)

        avg_return = np.mean(eval_returns)
        success_rate = total_successes / num_episodes

        print(f"Average undiscounted return over {num_episodes} episodes: {avg_return:.2f}")
        print(f"Porcentaje de éxito en evaluación: {success_rate*100:.2f}%")

        return avg_return, success_rate, eval_returns, eval_successes, eval_lengths


# ======== GRÁFICAS DE EVALUACIÓN (sin medias) ========

def plot_reward_curve(returns, prefix="sarsa_navegacion_eval_reward"):
    returns = np.array(returns, dtype=float)
    plt.figure()
    plt.plot(returns)
    plt.xlabel("Episodio")
    plt.ylabel("Recompensa total")
    plt.title("Recompensa por episodio (evaluación, entorno navegacion)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}.png")


def plot_success_curve(successes, prefix="sarsa_navegacion_eval_success"):
    successes = np.array(successes, dtype=float)
    plt.figure()
    plt.plot(successes)
    plt.xlabel("Episodio")
    plt.ylabel("Success (0/1)")
    plt.title("Success por episodio (evaluación, entorno navegacion)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}.png")


def plot_steps_curve(lengths, prefix="sarsa_navegacion_eval_steps"):
    lengths = np.array(lengths, dtype=float)
    plt.figure()
    plt.plot(lengths)
    plt.xlabel("Episodio")
    plt.ylabel("Pasos")
    plt.title("Pasos por episodio (evaluación, entorno navegacion)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}.png")


# ========= Guardar/cargar también el IHT =========

def save_agent_npz(agent: SarsaAgent, feedback: FeedbackConstruction, path: str):
    W = np.vstack(agent.weights)  # (num_actions, feature_size)

    np.savez(
        path,
        weights=W,
        learning_rate=agent.learning_rate,
        discount_factor=agent.discount_factor,
        epsilon=agent.epsilon,
        num_actions=agent.num_actions,
        feature_size=agent.feature_size,
        iht=np.array([feedback.iht], dtype=object),
    )
    print(f"Agente guardado en {path}")


def load_agent_npz(env, feedback: FeedbackConstruction, path: str) -> SarsaAgent:
    data = np.load(path, allow_pickle=True)

    W = data["weights"]
    saved_lr = float(data["learning_rate"])
    saved_gamma = float(data["discount_factor"])
    saved_eps = float(data["epsilon"])
    saved_num_actions = int(data["num_actions"])
    saved_feature_size = int(data["feature_size"])

    iht_arr = data["iht"]
    loaded_iht = iht_arr[0] if isinstance(iht_arr, np.ndarray) else iht_arr
    feedback.iht = loaded_iht

    agent = SarsaAgent(env, feedback,
                       learning_rate=saved_lr,
                       discount_factor=saved_gamma,
                       epsilon=saved_eps)

    if agent.num_actions != saved_num_actions:
        raise ValueError(f"Num actions distinto: guardado {saved_num_actions}, actual {agent.num_actions}")
    if agent.feature_size != saved_feature_size:
        raise ValueError(f"feature_size distinto: guardado {saved_feature_size}, actual {agent.feature_size}")
    if W.shape != (agent.num_actions, agent.feature_size):
        raise ValueError(f"Shape de pesos incompatible: {W.shape} vs ({agent.num_actions}, {agent.feature_size})")

    agent.weights = [W[i].copy() for i in range(W.shape[0])]
    print(f"Agente cargado desde {path}")
    return agent


# ===================== MAIN =====================

if __name__ == "__main__":
    MODE = "train"
    if len(sys.argv) > 1:
        MODE = sys.argv[1].lower()

    USE_WAREHOUSE = False

    if USE_WAREHOUSE:
        env = WarehouseEnv(just_pick=True, random_objects=False, render_mode=None)
        warehouse_width = env.width
        warehouse_height = env.height
        target_area = env.delivery_area
    else:
        env = Navegacion()
        warehouse_width = 10.0
        warehouse_height = 10.0
        target_area = (2.5, 8, 1.0, 2.0)

    n_tiles_width = 15
    n_tiles_height = 15
    n_tilings = 8

    feedback = FeedbackConstruction(
        (warehouse_width, warehouse_height),
        (n_tiles_width, n_tiles_height),
        n_tilings,
        target_area
    )

    MODEL_PATH = "models/agente_definitivo_navegacion.npz"

    if MODE == "train":

        agent = SarsaAgent(
            env,
            feedback,
            learning_rate=0.01,
            discount_factor=0.995,
            epsilon=0.8
        )

        agent.train(num_episodes=30000)
        save_agent_npz(agent, feedback, MODEL_PATH)

    elif MODE == "eval":
        agent = load_agent_npz(env, feedback, MODEL_PATH)
        avg_ret, succ_rate, eval_returns, eval_successes, eval_lengths = agent.evaluate(num_episodes=100)
        plot_reward_curve(eval_returns, prefix="sarsa_navegacion_eval_reward")
        plot_success_curve(eval_successes, prefix="sarsa_navegacion_eval_success")
        plot_steps_curve(eval_lengths, prefix="sarsa_navegacion_eval_steps")

    else:
        raise ValueError("Modo desconocido. Usa: python agente.py train  o  python agente.py eval")
