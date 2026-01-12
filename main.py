import os
from classes import ImgMaskDataset, UNet
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from utils import compute_ce_loss, evaluate_ce

def main():
    root = "data/isic2016"
    images_dir = os.path.join(root, "images")
    masks_dir = os.path.join(root, "masks")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    ds = ImgMaskDataset(images_dir, masks_dir, size=512, augment=True)

    n = len(ds)
    n_val = int(0.15 * n)
    n_train = n - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])

    val_ds.dataset.augment = False

    train_loader = DataLoader(
        train_ds, batch_size=2, shuffle=True, num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False
    )

    model = UNet(input_channels=3, output_channels=2, base=64).to(device)

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)

    best_val_loss = float("inf")

    for epoch in range(1, 11):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        running = 0.0

        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)

            loss = compute_ce_loss(model, x, y, loss_fn)
            loss.backward()
            opt.step()

            running += loss.item()
            running_avg = running / (pbar.n + 1)
            pbar.set_postfix(train_loss=running_avg)

        val_loss = evaluate_ce(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch}: train_loss={running_avg:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "unet_isic_best.pt")
            print("  saved best model")

    print("Done. Best val_loss:", best_val_loss)


if __name__ == "__main__":
    main()