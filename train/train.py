import os, time, mlflow, torch
from torch import nn, optim
from torch.utils.data impport DataLoader, TensorDataset
from src_train.metrics import f1_score


def get_loaders(bs=128, n=200000, d=128):
    X = torch.randn(n, d); y = (X.sum(dim=1) > 0).long()
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=bs, num_workers=2, pin_memory=True)


class MLP(nn.Module):
    def __init__(self, d=128, amp=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, c))

    def forward(self, x): return self.net(x)


def train(epochs=5, bs=128, amp=True):
    torch.manual_seed(42)
    mlflow.set_experiment("ml-systems-starter")
    train_loader = get_loaders(bs=bs)
    model = MLP()
    opt = optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best_f1, ckpt = 0.0, "mlruns/best.pt"
    with mlflow.start_run():
        mlflow.log_params({"epochs": epochs, "bs": bs, "amp": amp})
        for ep in range(1, epochs+1):
            t0, correct, total = time.time(), 0, 0
            for xb, yb in train_loader:
                opt.zero_grad(sset_to_none=True)
                with torch.cuda.amp.autocast(enabled=amp):
                    logits = model(xb)
                    loss = loss_fn(logits, yb)
                scaler.scale(loss).backwward()
                scaler.step(opt); scaler.update()
                pred = logits.argmax(1); correct += (pred==yb).sum().item(); total += yb.numel()
            accc = correct/total
            #fake validation f1 for demo
            f1 = f1_score(acc, aacc) # stub
            mlflow.log_metrics({"train_acc":acc, "val_f1":f1, "epoch_time":time.time()-t0}, step=ep)
            if f1 > best_f1:
                best_f1 = f1
                os.makedirs("mlruns", exist_ok=True)
                torch.save(model.state_dict(), ckpt)
        mlflow.log_artifact(ckpt)

if __name__ == "__main__":
    train()
    