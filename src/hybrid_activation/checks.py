"""Implementation checks: derivatives, bounds, sigmoid recovery, models, minibatch order."""

import math

import torch

from .activations import HybridActivation, RecursiveBaseline
from .config import CONFIG
from .data import make_train_loader
from .models import METHODS, build_model, make_initial_affine_state


def check_hybrid_activation(cfg=CONFIG):
    x = torch.linspace(-6.0, 6.0, 1001, dtype=torch.float64, device="cpu")

    settings = cfg["hybrid"]
    common = {
        "alpha": settings["alpha_initial"],
        "epsilon": settings["epsilon"],
        "a": settings["a"],
        "b": settings["b"],
        "N": settings["N"],
    }

    for single_frequency in (False, True):
        for learnable in (False, True):
            act = HybridActivation(
                **common, learnable=learnable, single_frequency=single_frequency
            ).to(device="cpu", dtype=torch.float64)

            label = (
                f"{'single' if single_frequency else 'multiscale'} / "
                f"{'learnable' if learnable else 'fixed'}"
            )

            x_check = x.clone().requires_grad_(True)
            y = act(x_check)

            assert y.shape == x.shape
            assert torch.isfinite(y).all().item()

            with torch.no_grad():
                w = act.perturbation(x)
                rho = act.alpha * act.epsilon_value
                sigmoid = torch.sigmoid(x)
                tolerance = 1e-12

                assert (w.abs() <= 1.0 + tolerance).all().item()
                assert (y.detach() >= (1.0 - rho) * sigmoid - tolerance).all().item()
                assert (y.detach() <= (1.0 + rho) * sigmoid + tolerance).all().item()

            derivative_auto = torch.autograd.grad(y.sum(), x_check)[0]

            with torch.no_grad():
                derivative_formula = act.analytical_input_derivative(x)
                input_error = (derivative_auto - derivative_formula).abs().max().item()

            torch.testing.assert_close(
                derivative_auto, derivative_formula, rtol=1e-10, atol=1e-12
            )

            if single_frequency:
                torch.testing.assert_close(
                    act.perturbation(x), torch.cos(math.pi * x), rtol=1e-10, atol=1e-12
                )

            expected_parameters = 1 if learnable else 0
            actual_parameters = sum(p.numel() for p in act.parameters())
            assert actual_parameters == expected_parameters

            if learnable:
                beta_errors = []

                for value in (-1.17, -0.43, 0.12, 0.79, 1.31):
                    point = torch.tensor(value, dtype=torch.float64)
                    output = act(point)
                    beta_auto = torch.autograd.grad(output, act.beta)[0]

                    with torch.no_grad():
                        alpha = act.alpha
                        beta_formula = (
                            act.epsilon_value
                            * torch.sigmoid(point)
                            * act.perturbation(point)
                            * alpha
                            * (1.0 - alpha)
                        )

                    torch.testing.assert_close(
                        beta_auto, beta_formula, rtol=1e-10, atol=1e-12
                    )
                    beta_errors.append((beta_auto - beta_formula).abs().item())

                print(
                    f"PASS: {label}; input error={input_error:.3e}; "
                    f"beta error={max(beta_errors):.3e}"
                )
            else:
                print(f"PASS: {label}; input error={input_error:.3e}")

    for single_frequency in (False, True):
        zero_act = HybridActivation(
            **{**common, "alpha": 0.0},
            learnable=False,
            single_frequency=single_frequency,
        ).to(device="cpu", dtype=torch.float64)

        torch.testing.assert_close(zero_act(x), torch.sigmoid(x), rtol=0.0, atol=0.0)

    print("PASS: alpha = 0 exactly recovers sigmoid on test inputs.")


def check_recursive_baseline():
    def direct_recursion(x, depth):
        if depth == 0:
            return torch.tanh(x)
        return 0.5 * direct_recursion(0.9 * x + 0.1, depth - 1) + torch.sin(x)

    x = torch.linspace(
        -6.0, 6.0, 1001, dtype=torch.float64, device="cpu", requires_grad=True
    )

    activation = RecursiveBaseline()
    y_expanded = activation(x)
    y_recursive = direct_recursion(x, depth=3)

    assert y_expanded.shape == x.shape
    assert torch.isfinite(y_expanded).all().item()
    assert sum(p.numel() for p in activation.parameters()) == 0

    torch.testing.assert_close(y_expanded, y_recursive, rtol=1e-10, atol=1e-12)

    derivative_expanded = torch.autograd.grad(y_expanded.sum(), x)[0]
    derivative_recursive = torch.autograd.grad(y_recursive.sum(), x)[0]

    with torch.no_grad():
        derivative_formula = activation.analytical_input_derivative(x)

    torch.testing.assert_close(
        derivative_expanded, derivative_recursive, rtol=1e-10, atol=1e-12
    )
    torch.testing.assert_close(
        derivative_expanded, derivative_formula, rtol=1e-10, atol=1e-12
    )

    print("PASS: recursive baseline matches the depth-3 recursion and its analytical derivative.")


def check_benchmark_models(cfg=CONFIG):
    initial_state = make_initial_affine_state(seed=0, cfg=cfg)
    affine_count = sum(tensor.numel() for tensor in initial_state.values())
    x = torch.zeros((4, 1, 28, 28), dtype=torch.float32)

    for method in METHODS:
        model = build_model(method, initial_state, cfg=cfg)

        for key, tensor in model.affine_layers.state_dict().items():
            torch.testing.assert_close(tensor, initial_state[key], rtol=0.0, atol=0.0)

        expected_extra = 2 if method.endswith("_learnable") else 0
        parameter_count = sum(p.numel() for p in model.parameters())
        assert parameter_count == affine_count + expected_extra

        for activation in model.activations:
            if isinstance(activation, HybridActivation):
                torch.testing.assert_close(
                    activation.alpha.detach(),
                    torch.tensor(cfg["hybrid"]["alpha_initial"], dtype=torch.float32),
                    rtol=1e-6,
                    atol=1e-7,
                )

        with torch.no_grad():
            logits = model(x)

        assert logits.shape == (4, 10)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all().item()

        print(
            f"PASS: {method}; parameters={parameter_count:,}; "
            "initial affine parameters identical"
        )


def check_minibatch_order(datasets, cfg=CONFIG):
    for dataset_name in datasets:
        loader_a, sampler_a = make_train_loader(datasets, dataset_name, seed=0, cfg=cfg)
        loader_b, sampler_b = make_train_loader(datasets, dataset_name, seed=0, cfg=cfg)

        for epoch in (0, 1):
            sampler_a.set_epoch(epoch)
            sampler_b.set_epoch(epoch)

            order_a = torch.tensor(list(sampler_a))
            order_b = torch.tensor(list(sampler_b))

            assert torch.equal(order_a, order_b)
            torch.testing.assert_close(
                torch.sort(order_a).values,
                torch.arange(len(loader_a.dataset)),
                rtol=0,
                atol=0,
            )

        sampler_a.set_epoch(0)
        first = torch.tensor(list(sampler_a))
        sampler_a.set_epoch(1)
        second = torch.tensor(list(sampler_a))
        assert not torch.equal(first, second)

        sampler_a.set_epoch(0)
        sampler_b.set_epoch(0)
        images_a, labels_a = next(iter(loader_a))
        images_b, labels_b = next(iter(loader_b))
        assert torch.equal(images_a, images_b)
        assert torch.equal(labels_a, labels_b)

        print(f"PASS: {dataset_name}; same seed and epoch give identical minibatch order.")
