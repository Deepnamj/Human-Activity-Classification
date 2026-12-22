"""Small neural network that classifies a pose feature vector."""
import numpy as np
import torch
from torch import nn

from pose import mirror

CLASSES = ["standing", "walking"]


def build():
    return nn.Sequential(
        nn.Linear(51, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(32, 1),
    )


def fit(X, y, X_val=None, y_val=None, epochs=200, seed=42):
    """Train with mirroring and keypoint jitter; keep the best validation epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.concatenate([X, np.stack([mirror(f) for f in X])])
    y = np.concatenate([y, y])
    net = build()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    target = torch.tensor(y, dtype=torch.float32)
    best, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        noisy = X + rng.normal(0, 0.01, X.shape).astype(np.float32)
        for idx in torch.randperm(len(X)).split(32):
            opt.zero_grad()
            loss_fn(net(torch.from_numpy(noisy[idx.numpy()]))[:, 0], target[idx]).backward()
            opt.step()
        if X_val is not None:
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(torch.from_numpy(X_val))[:, 0],
                            torch.tensor(y_val, dtype=torch.float32)).item()
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    if best_state:
        net.load_state_dict(best_state)
    return net.eval()


def predict(net, X):
    """Probability of walking for each row of X."""
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(np.atleast_2d(X)))[:, 0]).numpy()
