# model_loader.py
# Load TRACE Stage 1 uLSTM model from checkpoint.
# Architecture MUST match Kaggle training notebook Cell 7:
#   Embedding(1024, 128) -> LSTM(128, 64) -> Dropout(0.3) -> FC1(64,32) -> FC2(32,1)

import torch
import torch.nn as nn


class Clear_uLSTM(nn.Module):
    """Stateful micro-LSTM for ransomware detection.

    Must match thesis/CLEAR_uLSTM_Kaggle_Cap_Benign.ipynb Cell 7 exactly.
    """

    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        last = self.dropout(out[:, -1, :])
        logits = self.fc2(torch.relu(self.fc1(last))).squeeze(-1)
        return logits, hidden


def load_model(checkpoint_path, device=None):
    """Load Stage 1 uLSTM from checkpoint.

    Args:
        checkpoint_path: Path to best_clear_ulstm.pth
        device: torch.device (default: cpu)

    Returns:
        (model, config_dict)
    """
    if device is None:
        device = torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    cfg = ckpt.get("config", {})
    model = Clear_uLSTM(
        vocab_size=cfg.get("vocab_size", 1024),
        embed_dim=cfg.get("embed_dim", 128),
        hidden_size=cfg.get("hidden_size", 64),
        num_layers=cfg.get("num_layers", 1),
    )

    # Extract state dict (handle different checkpoint formats)
    state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))

    # Unwrap torch.compile prefix if present
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)

    epoch = ckpt.get("epoch", "?")
    val_loss = ckpt.get("val_loss", 0.0)
    print(f"[MODEL] Loaded epoch={epoch}, val_loss={val_loss:.4f}, "
          f"params={sum(p.numel() for p in model.parameters()):,}")

    return model, cfg
