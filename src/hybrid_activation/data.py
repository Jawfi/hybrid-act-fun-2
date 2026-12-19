"""Stratified train/validation split, diagnostic subsets, deterministic samplers and loaders."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler, Subset

from .config import CONFIG


def create_split_indices(targets, cfg=CONFIG):
    split_generator = torch.Generator(device="cpu")
    split_generator.manual_seed(cfg["split_seed"])

    class_counts = torch.bincount(targets, minlength=10)

    assert class_counts.numel() == 10
    assert (class_counts > 0).all().item()

    total_size = targets.numel()
    validation_size = cfg["validation_size"]

    quotas = class_counts.to(torch.float64) * validation_size / total_size
    validation_counts = torch.floor(quotas).to(torch.long)

    remainder = validation_size - int(validation_counts.sum().item())
    fractional_parts = quotas - validation_counts

    allocation_order = sorted(
        range(10),
        key=lambda class_id: (-fractional_parts[class_id].item(), class_id),
    )

    for class_id in allocation_order[:remainder]:
        validation_counts[class_id] += 1

    train_parts = []
    validation_parts = []

    for class_id in range(10):
        class_indices = torch.where(targets == class_id)[0]

        permutation = torch.randperm(class_indices.numel(), generator=split_generator)
        class_indices = class_indices[permutation]

        validation_count = int(validation_counts[class_id].item())

        assert 0 < validation_count < class_indices.numel()

        validation_parts.append(class_indices[:validation_count])
        train_parts.append(class_indices[validation_count:])

    train_indices = torch.cat(train_parts)
    validation_indices = torch.cat(validation_parts)

    train_indices = train_indices[
        torch.randperm(train_indices.numel(), generator=split_generator)
    ]
    validation_indices = validation_indices[
        torch.randperm(validation_indices.numel(), generator=split_generator)
    ]

    diagnostic_generator = torch.Generator(device="cpu")
    diagnostic_generator.manual_seed(cfg["diagnostics"]["seed"])

    diagnostic_order = torch.randperm(
        validation_indices.numel(), generator=diagnostic_generator
    )

    activation_size = cfg["diagnostics"]["activation_subset_size"]
    gradient_size = cfg["diagnostics"]["gradient_batch_size"]

    assert 0 < gradient_size <= activation_size <= validation_indices.numel()

    diagnostic_indices = validation_indices[diagnostic_order[:activation_size]]

    return {
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "activation_diagnostic_indices": diagnostic_indices.clone(),
        "gradient_diagnostic_indices": diagnostic_indices[:gradient_size].clone(),
    }


def verify_split(indices, targets, cfg=CONFIG):
    train_indices = indices["train_indices"]
    validation_indices = indices["validation_indices"]

    assert train_indices.numel() == cfg["train_size"]
    assert validation_indices.numel() == cfg["validation_size"]

    combined = torch.cat([train_indices, validation_indices])
    torch.testing.assert_close(
        torch.sort(combined).values,
        torch.arange(targets.numel(), dtype=torch.long),
        rtol=0,
        atol=0,
    )

    original_counts = torch.bincount(targets, minlength=10)
    validation_counts = torch.bincount(targets[validation_indices], minlength=10)
    expected = (
        original_counts.to(torch.float64) * cfg["validation_size"] / targets.numel()
    )

    assert validation_counts.sum().item() == cfg["validation_size"]
    assert ((validation_counts.to(torch.float64) - expected).abs() < 1.0).all().item()

    for key in ("activation_diagnostic_indices", "gradient_diagnostic_indices"):
        assert torch.isin(indices[key], validation_indices).all().item()
        assert indices[key].unique().numel() == indices[key].numel()

    return original_counts, validation_counts


def prepare_datasets(data_dir, split_dir, cfg=CONFIG, names=None, dataset_classes=None, verbose=True):
    """Download (if needed), build or verify the saved split, and return subset datasets.

    An existing split file is verified against the freshly computed split and is never overwritten.
    """
    from torchvision import datasets, transforms

    if dataset_classes is None:
        dataset_classes = {
            "MNIST": datasets.MNIST,
            "FashionMNIST": datasets.FashionMNIST,
        }

    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    result = {}

    for name in (names or cfg["datasets"]):
        if verbose:
            print(f"Preparing {name}...")

        full_training_dataset = dataset_classes[name](
            root=str(data_dir),
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )

        targets = torch.as_tensor(
            full_training_dataset.targets, dtype=torch.long, device="cpu"
        )

        assert len(full_training_dataset) == cfg["train_size"] + cfg["validation_size"]

        indices = create_split_indices(targets, cfg)
        original_counts, validation_counts = verify_split(indices, targets, cfg)

        split_file = split_dir / f"{name}_indices.pt"

        if split_file.exists():
            saved = torch.load(split_file, map_location="cpu", weights_only=True)

            for key, values in indices.items():
                if key not in saved:
                    raise RuntimeError(f"Saved split is missing a field: {name}, {key}")
                if not torch.equal(saved[key], values):
                    raise RuntimeError(
                        f"Saved split differs: {name}, {key}. "
                        "No existing split file was overwritten."
                    )
            split_status = "existing split verified"
        else:
            torch.save(indices, split_file)
            split_status = "new split saved"

        subset_indices = {
            "train": indices["train_indices"],
            "validation": indices["validation_indices"],
            "activation_diagnostics": indices["activation_diagnostic_indices"],
            "gradient_diagnostics": indices["gradient_diagnostic_indices"],
        }

        result[name] = {
            "full_training": full_training_dataset,
            **{
                subset_name: Subset(full_training_dataset, values.tolist())
                for subset_name, values in subset_indices.items()
            },
        }

        if verbose:
            print(
                f"PASS: {name}; train={len(result[name]['train']):,}; "
                f"validation={len(result[name]['validation']):,}; {split_status}"
            )
            print("Original class counts:", original_counts.tolist())
            print("Validation class counts:", validation_counts.tolist())

    return result


class EpochPermutationSampler(Sampler):
    """Training order depends only on (seed, epoch), so it is shared across methods."""

    def __init__(self, dataset_size, seed):
        self.dataset_size = int(dataset_size)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self.epoch)

        return iter(torch.randperm(self.dataset_size, generator=generator).tolist())

    def __len__(self):
        return self.dataset_size


def make_train_loader(datasets, dataset_name, seed, cfg=CONFIG):
    dataset = datasets[dataset_name]["train"]

    sampler = EpochPermutationSampler(dataset_size=len(dataset), seed=seed)

    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        sampler=sampler,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        generator=loader_generator,
    )

    return loader, sampler


def make_evaluation_loader(datasets, dataset_name, subset_name, cfg=CONFIG):
    allowed_subsets = {"validation", "activation_diagnostics", "gradient_diagnostics"}

    if subset_name not in allowed_subsets:
        raise ValueError(f"Unsupported evaluation subset: {subset_name}")

    batch_size = (
        cfg["diagnostics"]["gradient_batch_size"]
        if subset_name == "gradient_diagnostics"
        else cfg["batch_size"]
    )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg["diagnostics"]["seed"])

    return DataLoader(
        datasets[dataset_name][subset_name],
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        generator=generator,
    )
