"""LCNN training, evaluation, benchmarking, and export for prepared batches.

Requires PyTorch and Matplotlib. Supply train, validation, and test loaders
that yield (inputs, labels). Inputs must be float32 tensors of shape
(batch_size, 1, num_features), with features in the same order across splits.
Labels must be int64 tensors of shape (batch_size,), with class IDs from 0
through len(class_names) - 1. Supply class_names in class ID order.
Install fvcore to enable FLOP estimates. The experiment also saves the
plots and a CPU-loadable TorchScript model named optimized_model.pt.

Example call with existing loaders
    model, results = run_experiment(train_loader, val_loader, test_loader,
                                    class_names, output_dir="results")
"""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from torch import nn


def adjust_channels(channels, width_mult):
    return max(1, int(channels * width_mult))


class depthwise_separable_conv(nn.Module):
    def __init__(self, nin, nout, kernelsize, stride, padding):
        super().__init__()
        self.depthwise = nn.Conv1d(
            nin, nin, kernel_size=kernelsize, stride=stride, padding=padding,
            groups=nin,
        )
        self.pointwise = nn.Conv1d(nin, nout, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class inception_block(nn.Module):
    def __init__(self, nin, nout, pool_size, reduce=True):
        super().__init__()
        self.reduce = reduce
        self.activation = nn.ReLU()
        self.block1_1 = depthwise_separable_conv(nin, nout, 11, 1, 5)
        self.block1_batch = nn.GroupNorm(num_groups=8, num_channels=nout)
        self.block2_1 = depthwise_separable_conv(nin, nout, 19, 1, 9)
        self.block2_batch = nn.GroupNorm(num_groups=8, num_channels=nout)
        self.block3_1 = depthwise_separable_conv(nin, nout, 27, 1, 13)
        self.block3_batch = nn.GroupNorm(num_groups=8, num_channels=nout)
        self.maxpool = nn.MaxPool1d(pool_size, padding=1, ceil_mode=True)
        if reduce:
            self.block4_1 = nn.Conv1d(nin, nout, kernel_size=1, stride=pool_size)
            self.block4_batch = nn.GroupNorm(num_groups=8, num_channels=nout)

    def forward(self, x):
        block1 = self.block1_batch(self.block1_1(x))
        block2 = self.block2_batch(self.block2_1(x))
        block3 = self.block3_batch(self.block3_1(x))
        z = block1 + block2 + block3
        if self.reduce:
            shortcut = self.block4_batch(self.block4_1(x))
            # Align the lengths while retaining the original pooling windows.
            pooled = self.maxpool(z)[..., :shortcut.size(-1)]
            z = pooled + shortcut
        else:
            z = z + x
        return self.activation(z)


class Separable_Inception_network(nn.Module):
    def __init__(self, classes, pool_size=2, width_mult=0.75):
        super().__init__()
        ch1 = adjust_channels(32, width_mult)
        ch2 = adjust_channels(64, width_mult)
        ch3 = adjust_channels(128, width_mult)
        self.conv1 = depthwise_separable_conv(1, ch1, 19, 2, 9)
        self.activation = nn.ReLU()
        self.inception_block1 = inception_block(ch1, ch2, pool_size)
        self.inception_block2 = inception_block(ch2, ch3, pool_size)
        self.adaptivepool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Conv1d(ch3, classes, kernel_size=1)
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = self.activation(self.conv1(x))
        x = self.inception_block1(x)
        x = self.inception_block2(x)
        x = self.dropout(self.adaptivepool(x))
        x = self.classifier(x).squeeze(-1)
        return self.logsoftmax(x)


def _run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += batch_size
    if not total:
        split = "Training" if training else "Validation"
        raise ValueError(f"{split} loader contains no examples.")
    return loss_sum / total, 100.0 * correct / total


def train_model(model, train_loader, val_loader, criterion, optimizer,
                num_epochs, device):
    history = []
    for epoch in range(1, num_epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model, train_loader, criterion, device, optimizer,
        )
        val_loss, val_accuracy = _run_epoch(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
        })
        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train loss {train_loss:.4f}, accuracy {train_accuracy:.2f}% | "
            f"Validation loss {val_loss:.4f}, accuracy {val_accuracy:.2f}%"
        )
    return history


@torch.no_grad()
def evaluate_model(model, test_loader, class_names, device):
    model.eval()
    num_classes = len(class_names)
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for inputs, labels in test_loader:
        predictions = model(inputs.to(device)).argmax(dim=1).cpu()
        indices = num_classes * labels.cpu() + predictions
        counts = torch.bincount(indices, minlength=num_classes ** 2)
        matrix += counts.reshape(num_classes, num_classes)

    support = matrix.sum(dim=1).tolist()
    correct = matrix.diagonal().tolist()
    total = sum(support)
    if not total:
        raise ValueError("Test loader contains no examples.")

    accuracy = 100.0 * sum(correct) / total
    per_class = {
        name: 100.0 * hits / count if count else None
        for name, hits, count in zip(class_names, correct, support)
    }
    print(f"Test accuracy {accuracy:.2f}% ({total} examples)")
    for name, count in zip(class_names, support):
        score = f"{per_class[name]:.2f}%" if count else "N/A"
        print(f"  {name}: {score} ({count} examples)")

    return {
        "test_accuracy": accuracy,
        "per_class_accuracy": per_class,
        "class_support": dict(zip(class_names, support)),
        "confusion_matrix": matrix,
    }


def plot_results(results, class_names, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = results["history"]
    epochs = [row["epoch"] for row in history]
    for metric, ylabel in (("loss", "Loss"), ("accuracy", "Accuracy (%)")):
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(epochs, [row[f"train_{metric}"] for row in history],
                marker="o", label="Training")
        ax.plot(epochs, [row[f"val_{metric}"] for row in history],
                marker="o", label="Validation")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend()
        fig.savefig(output_dir / f"{metric}_plot.png", dpi=300)
        plt.close(fig)

    matrix = results["confusion_matrix"].tolist()
    positions = range(len(class_names))
    size = max(6, 0.45 * len(class_names))
    fig, ax = plt.subplots(figsize=(size, size), layout="constrained")
    heatmap = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(positions, class_names, rotation=45, ha="right")
    ax.set_yticks(positions, class_names)
    ax.set(xlabel="Predicted protocol", ylabel="Actual protocol",
           title="Test confusion matrix")
    threshold = max(map(max, matrix)) / 2
    for row, counts in enumerate(matrix):
        for column, count in enumerate(counts):
            color = "white" if count > threshold else "black"
            ax.text(column, row, str(count), ha="center", va="center", color=color)
    fig.colorbar(heatmap, ax=ax)
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    scores = [results["per_class_accuracy"][name] for name in class_names]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(class_names))),
                           layout="constrained")
    ax.barh(positions, [score if score is not None else 0 for score in scores])
    ax.set_yticks(positions, [
        f"{name} ({results['class_support'][name]})" for name in class_names
    ])
    for index, score in enumerate(scores):
        if score is None:
            ax.annotate("N/A", (0, index), xytext=(4, 0),
                        textcoords="offset points", va="center")
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Accuracy (%)",
           title="Test accuracy by protocol (sample counts in parentheses)")
    fig.savefig(output_dir / "per_class_accuracy.png", dpi=300)
    plt.close(fig)


@torch.no_grad()
def count_flops(model, example):
    """Estimate forward FLOPs for one sample, counting a fused multiply-add once."""
    try:
        from fvcore.nn import FlopCountAnalysis
    except ModuleNotFoundError as error:
        if error.name != "fvcore":
            raise
        print("FLOP count unavailable. Install fvcore to enable it.")
        return None, {}

    model.eval()
    analysis = FlopCountAnalysis(model, (example[:1],)).unsupported_ops_warnings(False)
    total = analysis.total()
    unsupported = dict(analysis.unsupported_ops())
    print(f"Estimated FLOPs per sample {total:,} (fvcore)")
    if unsupported:
        print("Operators excluded from the FLOP count " + ", ".join(sorted(unsupported)))
    return total, unsupported


@torch.inference_mode()
def measure_inference_time(model, test_loader, device, example):
    """Time one test pass, including loading and input transfer, after warm-up."""
    model.eval()
    model(example.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    for inputs, _ in test_loader:
        model(inputs.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter() - started


def benchmark_inference(cpu_model, test_loader, example, training_device):
    timings = {"cpu": measure_inference_time(
        cpu_model, test_loader, torch.device("cpu"), example,
    )}
    print(f"CPU inference time for the full test set {timings['cpu']:.6f} s")
    if not torch.cuda.is_available():
        print("CUDA inference timings unavailable.")
        return timings

    cuda_device = training_device if training_device.type == "cuda" else torch.device("cuda")
    cuda_model = cpu_model.to(cuda_device)
    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = False
        timings["cuda"] = measure_inference_time(cuda_model, test_loader, cuda_device, example)
        print(f"CUDA inference time for the full test set {timings['cuda']:.6f} s")
        if torch.backends.cudnn.is_available() and torch.backends.cudnn.enabled:
            torch.backends.cudnn.benchmark = True
            timings["cuda_cudnn_benchmark"] = measure_inference_time(
                cuda_model, test_loader, cuda_device, example,
            )
            print(f"CUDA inference time with cuDNN benchmarking "
                  f"{timings['cuda_cudnn_benchmark']:.6f} s")
    finally:
        torch.backends.cudnn.benchmark = previous_benchmark
    return timings


def export_torchscript(cpu_model, path):
    scripted_model = torch.jit.script(cpu_model.eval())
    try:
        scripted_model = torch.jit.freeze(scripted_model)
    except RuntimeError as error:
        print(f"TorchScript freezing failed. Saving the scripted model. {error}")
    torch.jit.save(scripted_model, str(path))
    print(f"TorchScript model saved to {path}")


def run_experiment(train_loader, val_loader, test_loader, class_names,
                   output_dir="results", *, num_epochs=27, learning_rate=0.001,
                   pool_size=2, width_mult=0.75, device="cpu"):
    """Train, evaluate, benchmark, export, and return (model, results)."""
    class_names = tuple(class_names)
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("Provide one unique name for each class.")
    if num_epochs < 1:
        raise ValueError("num_epochs must be at least 1.")

    device = torch.device(device)
    model = Separable_Inception_network(len(class_names), pool_size, width_mult)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, num_epochs, device,
    )
    results = evaluate_model(model, test_loader, class_names, device)
    results["history"] = history
    results["num_parameters"] = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model parameters {results['num_parameters']:,}")
    plot_results(results, class_names, output_dir)

    cpu_model = deepcopy(model).cpu().eval()
    example, _ = next(iter(test_loader))
    example = example.cpu()
    results["flops_per_sample"], results["flop_unsupported_ops"] = count_flops(cpu_model, example)
    export_path = Path(output_dir) / "optimized_model.pt"
    export_torchscript(cpu_model, export_path)
    results["torchscript_path"] = export_path
    results["inference_seconds"] = benchmark_inference(cpu_model, test_loader, example, device)
    return model, results
