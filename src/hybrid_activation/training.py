"""Training and evaluation loops with non-finite guards."""

import time

import torch
import torch.nn as nn

from .config import CONFIG

TRAIN_DEVICE = torch.device("cpu")
TRAIN_DTYPE = torch.float32


def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def require_finite_gradients(model):
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient for trainable parameter: {name}")

        if not torch.isfinite(parameter.grad).all().item():
            raise RuntimeError(f"Non-finite gradient detected: {name}")


def require_finite_parameters(model):
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all().item():
            raise RuntimeError(f"Non-finite parameter detected: {name}")


def train_one_epoch(model, loader, sampler, optimizer, epoch_index, device=TRAIN_DEVICE):
    model.train()
    sampler.set_epoch(epoch_index)

    criterion = nn.CrossEntropyLoss(reduction="mean")

    loss_sum = 0.0
    correct = 0
    sample_count = 0

    synchronize_device(device)
    start_time = time.perf_counter()

    for images, labels in loader:
        images = images.to(device=device, dtype=TRAIN_DTYPE)
        labels = labels.to(device=device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite training logits detected.")

        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss detected.")

        loss.backward()
        require_finite_gradients(model)

        optimizer.step()
        require_finite_parameters(model)

        batch_size = labels.size(0)

        loss_sum += loss.detach().item() * batch_size
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        sample_count += batch_size

    synchronize_device(device)
    training_seconds = time.perf_counter() - start_time

    if sample_count != len(loader.dataset):
        raise RuntimeError("Training sample count does not match dataset size.")

    return {
        "loss": loss_sum / sample_count,
        "accuracy_percent": 100.0 * correct / sample_count,
        "sample_count": sample_count,
        "training_seconds": training_seconds,
    }


def evaluate_model(model, loader, device=TRAIN_DEVICE):
    previous_training_mode = model.training
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    loss_sum = 0.0
    correct = 0
    sample_count = 0

    try:
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device=device, dtype=TRAIN_DTYPE)
                labels = labels.to(device=device)

                logits = model(images)

                if not torch.isfinite(logits).all().item():
                    raise RuntimeError("Non-finite evaluation logits detected.")

                loss = criterion(logits, labels)

                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite evaluation loss detected.")

                loss_sum += loss.item()
                correct += (logits.argmax(dim=1) == labels).sum().item()
                sample_count += labels.size(0)
    finally:
        model.train(previous_training_mode)

    if sample_count != len(loader.dataset):
        raise RuntimeError("Evaluation sample count does not match dataset size.")

    return {
        "loss": loss_sum / sample_count,
        "accuracy_percent": 100.0 * correct / sample_count,
        "sample_count": sample_count,
    }


def make_optimizer(model, cfg=CONFIG):
    return torch.optim.Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
        betas=tuple(cfg["adam_betas"]),
        eps=cfg["adam_eps"],
        weight_decay=cfg["weight_decay"],
    )
