"""Fine-tune a vehicle make/model classifier on the Pakistani Cars Dataset. Run on Kaggle (GPU + Internet on).

Input dataset: fhsabf/pakistani-cars-dataset (94 classes, CC BY-NC 4.0: non-commercial use only).
Outputs in /kaggle/working: vmmr.pt, confusion.csv, vmmr_metrics.json
"""
import csv
import json
import time
from pathlib import Path

import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ARCH = "convnext_tiny.in12k_ft_in1k"
EPOCHS, BATCH, LR, SIZE = 12, 96, 4e-4, 224
OUT = Path("/kaggle/working")
ROOT = next(Path("/kaggle/input").glob("**/Train/Train")).parent.parent


def split_dir(name):
    return ROOT / name / name


def loaders():
    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.3),
        transforms.RandomGrayscale(0.1),
        transforms.ToTensor(), norm,
    ])
    eval_tf = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), norm])
    train = datasets.ImageFolder(split_dir("Train"), train_tf)
    val = datasets.ImageFolder(split_dir("Valid"), eval_tf)
    test = datasets.ImageFolder(split_dir("Test"), eval_tf)
    assert train.classes == val.classes == test.classes, "class folders differ between splits"
    kw = dict(batch_size=BATCH, num_workers=4, pin_memory=True, persistent_workers=True)
    return (DataLoader(train, shuffle=True, drop_last=True, **kw), DataLoader(val, **kw),
            DataLoader(test, **kw), train.classes)


def evaluate(model, loader, n, device):
    model.eval()
    conf = torch.zeros(n, n, dtype=torch.long)
    top1 = top3 = total = 0
    with torch.no_grad(), torch.autocast(device_type=device, enabled=device == "cuda"):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            t3 = model(x).topk(3, 1).indices
            top1 += (t3[:, 0] == y).sum().item()
            top3 += (t3 == y[:, None]).any(1).sum().item()
            total += len(y)
            for t, p in zip(y.cpu().tolist(), t3[:, 0].cpu().tolist()):
                conf[t, p] += 1
    return top1 / total, top3 / total, conf


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, test_dl, classes = loaders()
    n = len(classes)
    print(f"device={device} classes={n} train={len(train_dl.dataset)} val={len(val_dl.dataset)} "
          f"test={len(test_dl.dataset)}", flush=True)
    model = timm.create_model(ARCH, pretrained=True, num_classes=n).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best = 0.0
    for epoch in range(EPOCHS):
        model.train()
        t0, running = time.time(), 0.0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if i % 200 == 0:
                print(f"  epoch {epoch + 1} step {i}/{len(train_dl)} loss {loss.item():.3f}", flush=True)
        top1, top3, _ = evaluate(model, val_dl, n, device)
        print(f"epoch {epoch + 1:02d} loss {running / len(train_dl):.3f} val_top1 {top1:.4f} "
              f"val_top3 {top3:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if top1 > best:
            best = top1
            torch.save({"arch": ARCH, "classes": classes, "state_dict": model.state_dict()}, OUT / "vmmr.pt")

    model.load_state_dict(torch.load(OUT / "vmmr.pt", map_location=device)["state_dict"])
    top1, top3, conf = evaluate(model, test_dl, n, device)
    print(f"VMMR RESULT test: top1={top1:.4f} top3={top3:.4f} (best val top1={best:.4f})", flush=True)
    (OUT / "vmmr_metrics.json").write_text(json.dumps(
        {"arch": ARCH, "epochs": EPOCHS, "val_top1": best, "test_top1": top1, "test_top3": top3}))
    with open(OUT / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true"] + classes)
        for c, row in zip(classes, conf.tolist()):
            w.writerow([c] + row)


if __name__ == "__main__":
    main()
