"""Activation-derivative, mixing-coefficient and parameter-gradient diagnostics.

Activation diagnostics use the fixed 1,024-image validation subset; gradient diagnostics use one fixed
minibatch of 128 validation images with mean-reduced cross-entropy. No optimizer step is performed and
existing parameter gradients are restored afterwards.
"""

import math

import torch
import torch.nn as nn

from .activations import HybridActivation
from .config import CONFIG
from .data import make_evaluation_loader
from .training import TRAIN_DEVICE, TRAIN_DTYPE, require_finite_gradients


def collect_diagnostics(model, datasets, dataset_name, device=TRAIN_DEVICE, cfg=CONFIG):
    previous_training_mode = model.training

    saved_gradients = {
        name: (None if parameter.grad is None else parameter.grad.detach().clone())
        for name, parameter in model.named_parameters()
    }

    derivative_values = [[] for _ in model.activations]

    result = {
        "activation_derivatives": {},
        "mixing": {},
        "parameter_gradients": {},
    }

    try:
        model.eval()

        activation_loader = make_evaluation_loader(
            datasets, dataset_name, "activation_diagnostics", cfg
        )

        for images, _ in activation_loader:
            with torch.no_grad():
                hidden = torch.flatten(
                    images.to(device=device, dtype=TRAIN_DTYPE), start_dim=1
                )

            for layer_index, (affine, activation) in enumerate(
                zip(model.affine_layers[:-1], model.activations)
            ):
                with torch.no_grad():
                    preactivation = affine(hidden)

                with torch.enable_grad():
                    diagnostic_input = preactivation.detach().requires_grad_(True)
                    diagnostic_output = activation(diagnostic_input)

                    derivative = torch.autograd.grad(
                        diagnostic_output.sum(),
                        diagnostic_input,
                        create_graph=False,
                    )[0]

                if not torch.isfinite(derivative).all().item():
                    raise RuntimeError(
                        f"Non-finite activation derivative: hidden layer {layer_index + 1}"
                    )

                derivative_values[layer_index].append(
                    derivative.detach().abs().reshape(-1).to(device="cpu", dtype=torch.float64)
                )

                hidden = diagnostic_output.detach()

        for layer_index, batches in enumerate(derivative_values, start=1):
            values = torch.cat(batches)

            result["activation_derivatives"][f"hidden_{layer_index}"] = {
                "count": values.numel(),
                "mean_absolute": values.mean().item(),
                "median_absolute": torch.quantile(values, 0.5).item(),
                "p95_absolute": torch.quantile(values, 0.95).item(),
                "maximum_observed_absolute": values.max().item(),
            }

        for layer_index, activation in enumerate(model.activations, start=1):
            if isinstance(activation, HybridActivation):
                with torch.no_grad():
                    alpha = activation.alpha.item()
                    epsilon = activation.epsilon_value.item()

                result["mixing"][f"hidden_{layer_index}"] = {
                    "learnable": activation.learnable,
                    "alpha": alpha,
                    "effective_amplitude": alpha * epsilon,
                }

        gradient_loader = make_evaluation_loader(
            datasets, dataset_name, "gradient_diagnostics", cfg
        )

        if len(gradient_loader) != 1:
            raise RuntimeError("Gradient diagnostics must use exactly one minibatch.")

        images, labels = next(iter(gradient_loader))
        images = images.to(device=device, dtype=TRAIN_DTYPE)
        labels = labels.to(device=device)

        model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels, reduction="mean")

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite diagnostic loss detected.")

            loss.backward()

        require_finite_gradients(model)

        def gradient_l2(parameters):
            squared_sum = sum(
                parameter.grad.detach().to(dtype=torch.float64).square().sum().item()
                for parameter in parameters
                if parameter.requires_grad and parameter.grad is not None
            )
            return math.sqrt(squared_sum)

        for layer_index, affine in enumerate(model.affine_layers, start=1):
            result["parameter_gradients"][f"affine_{layer_index}_l2"] = gradient_l2(
                affine.parameters()
            )

        result["parameter_gradients"]["full_model_l2"] = gradient_l2(model.parameters())
        result["parameter_gradients"]["diagnostic_loss"] = loss.detach().item()
        result["parameter_gradients"]["batch_size"] = labels.numel()
        result["parameter_gradients"]["loss_reduction"] = "mean"

        return result

    finally:
        for name, parameter in model.named_parameters():
            parameter.grad = saved_gradients[name]

        model.train(previous_training_mode)
