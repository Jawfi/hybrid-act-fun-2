"""Protocol configuration (protocol version 1.0), as saved with the experiment outputs."""

CONFIG = {
    "protocol_version": "1.0",
    "datasets": ["MNIST", "FashionMNIST"],
    "split_seed": 2026,
    "train_size": 50000,
    "validation_size": 10000,
    "training_seeds": [0, 1, 2, 3, 4],
    "architecture": [784, 256, 128, 10],
    "batch_size": 128,
    "epochs": 50,
    "learning_rate": 1e-3,
    "adam_betas": [0.9, 0.999],
    "adam_eps": 1e-8,
    "weight_decay": 0.0,
    "training_dtype": "float32",
    "check_dtype": "float64",
    "hybrid": {
        "a": 0.5,
        "b": 2.0,
        "N": 4,
        "epsilon": 0.1,
        "alpha_initial": 0.25,
    },
    "diagnostics": {
        "seed": 2027,
        "activation_subset_size": 1024,
        "gradient_batch_size": 128,
        "loss_reduction": "mean",
    },
    "test_evaluation_enabled": False,
}
