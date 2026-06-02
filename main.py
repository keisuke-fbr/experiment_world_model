import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib
import gymnasium as gym

from world_model import WorldModel, collect_data, train, simulate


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
    # Step 3: シミュレーション
    # -------------------------------------------------------
    print("\n" + "=" * 50)
    print("Step 3: シミュレーション（世界モデルのみで軌跡を生成）")
    print("=" * 50)
    initial_state, _ = env.reset(seed=42)
    trajectory = simulate(model, initial_state, num_steps=200)
    trajectory = np.array(trajectory)
    print(f"生成した軌跡のステップ数: {len(trajectory)}")

    # -------------------------------------------------------
    # Step 4: 可視化
    # -------------------------------------------------------
    print("\n" + "=" * 50)
    print("Step 4: 可視化")
    print("=" * 50)

    labels = ["カートの位置", "カートの速度", "棒の角度", "棒の角速度"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("世界モデルによるシミュレーション結果", fontsize=14)

    # 各状態変数の軌跡
    for i, (ax, label) in enumerate(zip(axes[0], labels[:3])):
        ax.plot(trajectory[:, i], label="世界モデル", color="steelblue")
        ax.set_title(label)
        ax.set_xlabel("ステップ")
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[0][2].plot(trajectory[:, 3], label="世界モデル", color="steelblue")
    axes[0][2].set_title(labels[3])
    axes[0][2].set_xlabel("ステップ")
    axes[0][2].legend()
    axes[0][2].grid(True, alpha=0.3)

    # 損失の推移
    axes[1][0].plot(loss_history, color="tomato")
    axes[1][0].set_title("学習損失の推移")
    axes[1][0].set_xlabel("エポック")
    axes[1][0].set_ylabel("MSE Loss")
    axes[1][0].grid(True, alpha=0.3)

    # 棒の角度の拡大表示
    axes[1][1].plot(trajectory[:, 2], color="darkorange", label="棒の角度")
    axes[1][1].axhline(y=0.2095, color="red", linestyle="--", alpha=0.5, label="終了閾値")
    axes[1][1].axhline(y=-0.2095, color="red", linestyle="--", alpha=0.5)
    axes[1][1].set_title("棒の角度（詳細）")
    axes[1][1].set_xlabel("ステップ")
    axes[1][1].legend()
    axes[1][1].grid(True, alpha=0.3)

    # カートの位置の拡大表示
    axes[1][2].plot(trajectory[:, 0], color="seagreen", label="カートの位置")
    axes[1][2].axhline(y=2.4, color="red", linestyle="--", alpha=0.5, label="終了閾値")
    axes[1][2].axhline(y=-2.4, color="red", linestyle="--", alpha=0.5)
    axes[1][2].set_title("カートの位置（詳細）")
    axes[1][2].set_xlabel("ステップ")
    axes[1][2].legend()
    axes[1][2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("simulation_result.png", dpi=150, bbox_inches="tight")
    print("グラフを simulation_result.png に保存しました")

    env.close()


if __name__ == "__main__":
    main()
