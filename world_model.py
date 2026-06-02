import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class WorldModel(nn.Module):
    """
    世界モデル: 状態 × 行動 → 次の状態 を予測するニューラルネットワーク
    CartPole の状態は4次元、行動は0か1の2値
    """

    def __init__(self, state_dim=4, action_dim=1, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(self, state, action):
        # action を float に変換して結合
        action = action.float().unsqueeze(-1) if action.dim() == 1 else action.float()
        x = torch.cat([state, action], dim=-1)
        return self.net(x)


def collect_data(env, num_episodes=200):
    """
    CartPole 環境でランダムに行動してデータを収集する
    戻り値: (状態, 行動, 次の状態) のテンソル
    """
    states, actions, next_states = [], [], []

    for _ in range(num_episodes):
        state, _ = env.reset()
        done = False
        while not done:
            action = env.action_space.sample()
            next_state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            states.append(state)
            actions.append(action)
            next_states.append(next_state)

            state = next_state

    return (
        torch.tensor(states, dtype=torch.float32),
        torch.tensor(actions, dtype=torch.float32),
        torch.tensor(next_states, dtype=torch.float32),
    )


def train(model, states, actions, next_states, epochs=100, batch_size=256, lr=1e-3):
    """
    世界モデルを学習する
    損失関数: 予測した次の状態と実際の次の状態の MSE
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    dataset = TensorDataset(states, actions, next_states)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    loss_history = []

    for epoch in range(epochs):
        total_loss = 0.0
        for s, a, ns in loader:
            pred = model(s, a)
            loss = criterion(pred, ns)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:3d} / {epochs}  Loss: {avg_loss:.6f}")

    return loss_history


def simulate(model, initial_state, num_steps=200):
    """
    学習した世界モデル上でランダムな行動を与えてシミュレーションする
    実環境には一切触れず、世界モデルだけで軌跡を生成する
    """
    model.eval()
    trajectory = [initial_state]
    state = torch.tensor(initial_state, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        for _ in range(num_steps):
            action = torch.randint(0, 2, (1,)).float()
            next_state = model(state, action)
            trajectory.append(next_state.squeeze(0).numpy())
            state = next_state

    return trajectory