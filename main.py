import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib
import gymnasium as gym
import torch

from world_model import WorldModel, collect_data, train


def find_best_action_sequence(env, num_trials=100, num_steps=200, seed=0):
    """
    num_trials個のランダムな行動列を試して、最も長く続いたものを返す
    """
    best_actions = None
    best_length = 0
    best_trajectory = None

    for i in range(num_trials):
        np.random.seed(seed + i)
        actions = np.random.randint(0, 2, size=num_steps)

        trajectory = []
        state, _ = env.reset(seed=seed + i)
        trajectory.append(state)

        for action in actions:
            next_state, _, terminated, truncated, _ = env.step(int(action))
            trajectory.append(next_state)
            if terminated or truncated:
                break

        length = len(trajectory) - 1
        if length > best_length:
            best_length = length
            best_actions = actions[:length]
            best_trajectory = np.array(trajectory)
            best_seed = seed + i

    print(f"最長の行動列: {best_length} ステップ（{num_trials}試行中）")
    return best_actions, best_trajectory, best_seed


def main():
    # -------------------------------------------------------
    # Step 1: データ収集
    # -------------------------------------------------------
    print("=" * 50)
    print("Step 1: データ収集")
    print("=" * 50)
    env = gym.make("CartPole-v1")
    states, actions, next_states = collect_data(env, num_episodes=200)
    print(f"収集データ数: {len(states)} サンプル")

    # -------------------------------------------------------
    # Step 2: 世界モデルの学習
    # -------------------------------------------------------
    print("\n" + "=" * 50)
    print("Step 2: 世界モデルの学習")
    print("=" * 50)
    model = WorldModel(state_dim=4, action_dim=1, hidden_dim=64)
    loss_history = train(model, states, actions, next_states, epochs=100)

    # -------------------------------------------------------
    # Step 3: 最長の行動列を探す
    # -------------------------------------------------------
    print("\n" + "=" * 50)
    print("Step 3: 最長の行動列を探索")
    print("=" * 50)
    best_actions, real_trajectory, best_seed = find_best_action_sequence(
        env, num_trials=100, num_steps=200, seed=0
    )
    gameover_step = len(real_trajectory) - 1
    initial_state = real_trajectory[0]
    print(f"採用した行動列: {gameover_step} ステップ")

    # -------------------------------------------------------
    # Step 4: 世界モデルで同じ行動列をシミュレーション
    # -------------------------------------------------------
    print("\n" + "=" * 50)
    print("Step 4: 世界モデルでシミュレーション")
    print("=" * 50)
    model.eval()
    wm_trajectory = [initial_state]
    state = torch.tensor(initial_state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        for action in best_actions:
            a = torch.tensor([action], dtype=torch.float32)
            next_state = model(state, a)
            wm_trajectory.append(next_state.squeeze(0).numpy())
            state = next_state
    wm_trajectory = np.array(wm_trajectory)

    print(f"世界モデルのシミュレーション: {len(wm_trajectory) - 1} ステップ")

    # -------------------------------------------------------
    # Step 5: 可視化
    # -------------------------------------------------------
    print("\n" + "=" * 50)
    print("Step 5: 可視化")
    print("=" * 50)

    labels = ["カートの位置", "カートの速度", "棒の角度", "棒の角速度"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        f"世界モデル vs 実環境：同じ行動列でのシミュレーション比較（{gameover_step}ステップ）",
        fontsize=13
    )

    steps = np.arange(len(real_trajectory))

    # 各状態変数の比較（4つ）
    for i, (ax, label) in enumerate(zip(axes.flatten()[:4], labels)):
        ax.plot(steps, wm_trajectory[:, i], label="世界モデル", color="steelblue", linewidth=2)
        ax.plot(steps, real_trajectory[:, i], label="実環境", color="tomato", linewidth=2, linestyle="--")
        ax.set_title(label)
        ax.set_xlabel("ステップ")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 学習損失の推移
    axes[1][1].plot(loss_history, color="tomato")
    axes[1][1].set_title("学習損失の推移")
    axes[1][1].set_xlabel("エポック")
    axes[1][1].set_ylabel("MSE Loss")
    axes[1][1].grid(True, alpha=0.3)

    # 予測誤差の推移
    error = np.abs(wm_trajectory - real_trajectory)
    axes[1][2].plot(error[:, 0], label="カートの位置", color="steelblue")
    axes[1][2].plot(error[:, 1], label="カートの速度", color="tomato")
    axes[1][2].plot(error[:, 2], label="棒の角度", color="darkorange")
    axes[1][2].plot(error[:, 3], label="棒の角速度", color="purple")
    axes[1][2].set_title("予測誤差の推移（絶対値）")
    axes[1][2].set_xlabel("ステップ")
    axes[1][2].set_ylabel("絶対誤差")
    axes[1][2].legend()
    axes[1][2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("simulation_result.png", dpi=150, bbox_inches="tight")
    print("グラフを simulation_result.png に保存しました")

    env.close()


if __name__ == "__main__":
    main()