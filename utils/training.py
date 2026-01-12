import torch
from torchvision.transforms import CenterCrop

def compute_ce_loss(model, x, y, loss_fn):
    logits = model(x)
    y_idx = y.squeeze(1).long()
    Hout, Wout = logits.shape[2], logits.shape[3]
    y_crop = CenterCrop((Hout, Wout))(y_idx)

    loss = loss_fn(logits, y_crop)
    return loss

@torch.no_grad()
def evaluate_ce(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = compute_ce_loss(model, x, y, loss_fn)
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)