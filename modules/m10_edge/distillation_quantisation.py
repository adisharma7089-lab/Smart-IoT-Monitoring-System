"""
modules/m10_edge/distillation_quantisation.py
M10 - Edge Deployment using Knowledge Distillation + INT8 Quantisation
Compresses trained models for Raspberry Pi / NVIDIA Jetson deployment.
Teacher → Student distillation + PyTorch INT8 quantisation + ONNX export.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import os
import time
import json

logger = logging.getLogger("M10_Edge")


class StudentFaultCNN(nn.Module):
    """
    Lightweight student network for edge deployment.
    ~4x fewer parameters than the teacher 1D CNN.
    """

    def __init__(self, input_length, num_classes, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool1d(x, 2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        x = self.drop(x)
        return self.fc(x)


class KnowledgeDistiller:
    """
    Knowledge Distillation trainer.
    Loss = alpha * KL(student_soft || teacher_soft) + (1-alpha) * CE(student, labels)
    Temperature T controls softness of teacher outputs.
    """

    def __init__(self, config, teacher_model, student_model, device=None):
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.teacher = teacher_model.to(self.device).eval()
        self.student = student_model.to(self.device)
        self.T = config.get("temperature", 4.0)
        self.alpha = config.get("alpha", 0.7)
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=1e-3)
        self.train_losses = []

    def distillation_loss(self, student_logits, teacher_logits, labels):
        """Combined KL-divergence (soft targets) + cross-entropy (hard labels)."""
        T = self.T
        # Soft target loss (KL divergence with temperature)
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / T, dim=1),
            F.softmax(teacher_logits / T, dim=1),
            reduction="batchmean"
        ) * (T ** 2)

        # Hard label loss
        hard_loss = F.cross_entropy(student_logits, labels)

        return self.alpha * soft_loss + (1 - self.alpha) * hard_loss

    def train(self, train_loader, val_loader=None):
        logger.info(f"Knowledge Distillation: T={self.T}, alpha={self.alpha}, device={self.device}")
        epochs = self.config.get("distill_epochs", 30)

        for epoch in range(epochs):
            self.student.train()
            epoch_loss = 0.0
            for X_b, y_b in train_loader:
                X_b = X_b.to(self.device)
                y_b = y_b.long().to(self.device)

                with torch.no_grad():
                    teacher_logits = self.teacher(X_b)

                student_logits = self.student(X_b)
                loss = self.distillation_loss(student_logits, teacher_logits, y_b)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            epoch_loss /= len(train_loader)
            self.train_losses.append(epoch_loss)

            if (epoch + 1) % 10 == 0:
                acc = self._evaluate_accuracy(val_loader) if val_loader else None
                msg = f"Epoch [{epoch+1}/{epochs}] Distill Loss: {epoch_loss:.4f}"
                if acc:
                    msg += f" | Val Acc: {acc:.3f}"
                logger.info(msg)

        return self.student

    def _evaluate_accuracy(self, loader):
        self.student.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.long().to(self.device)
                pred = self.student(X_b).argmax(1)
                correct += (pred == y_b).sum().item()
                total += len(y_b)
        return correct / total


class ModelCompressor:
    """
    Handles model quantisation and ONNX export for edge deployment.
    """

    def __init__(self, config):
        self.config = config

    def quantise_dynamic(self, model, calibration_loader=None,
                          path="outputs/models/m10_student_quantised.pt"):
        """
        INT8 quantisation for StudentFaultCNN.

        StudentFaultCNN is Conv1d-heavy with only two Linear layers.
        torch.quantization.quantize_dynamic only quantises {nn.Linear,
        nn.LSTM, nn.GRU} — Conv1d is excluded, so dynamic quant produces
        near-zero size reduction on this architecture.

        Strategy (in priority order):
          1. Static quantisation with calibration data — quantises Conv1d
             layers and achieves genuine 4x compression + 2-3x CPU speedup.
          2. If no calibration_loader is supplied, fall back to ONNX INT8
             export via onnxruntime quantization (runtime-agnostic, still
             quantises conv weights).
          3. Last resort: dynamic quant on Linear-only layers with a clear
             warning that compression will be minimal.
        """
        model.eval().cpu()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # ── Strategy 1: Static quantisation (preferred) ───────────────────────
        if calibration_loader is not None:
            try:
                import copy
                static_model = copy.deepcopy(model).cpu()

                static_model.qconfig = torch.quantization.get_default_qconfig("fbgemm")
                torch.quantization.prepare(static_model, inplace=True)

                # Calibration pass — collect activation statistics
                static_model.eval()
                with torch.no_grad():
                    for batch in calibration_loader:
                        x = (batch[0] if isinstance(batch, (list, tuple)) else batch).cpu()
                        static_model(x)

                quantised = torch.quantization.convert(static_model, inplace=True)
                torch.save(quantised.state_dict(), path)
                logger.info(f"Static INT8 quantised model saved (Conv1d included): {path}")
                return quantised
            except Exception as e:
                logger.warning(f"Static quantisation failed ({e}); trying ONNX INT8 export.")

        # ── Strategy 2: ONNX INT8 export (no calibration data needed) ─────────
        onnx_int8_path = path.replace(".pt", "_int8.onnx")
        try:
            import onnx  # noqa: F401
            from onnxruntime.quantization import quantize_dynamic as onnx_quantize_dynamic, QuantType
            # First export FP32 ONNX, then quantise in-place
            dummy = torch.randn(1, 1, self.config.get("input_length", 1024))
            fp32_onnx = path.replace(".pt", "_fp32.onnx")
            torch.onnx.export(
                model, dummy, fp32_onnx,
                input_names=["input"], output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                opset_version=11, export_params=True
            )
            onnx_quantize_dynamic(fp32_onnx, onnx_int8_path, weight_type=QuantType.QInt8)
            # Still save the FP32 torch state so the rest of the pipeline
            # (benchmark, compare_models) has a loadable .pt artefact
            torch.save(model.state_dict(), path)
            logger.info(
                f"ONNX INT8 model saved (Conv1d weights quantised): {onnx_int8_path}\n"
                f"FP32 PyTorch checkpoint saved for pipeline compatibility: {path}"
            )
            return model  # return original model; ONNX runtime is used at inference
        except ImportError:
            logger.warning("onnx / onnxruntime not installed; falling back to dynamic quant on Linear layers only.")
        except Exception as e:
            logger.warning(f"ONNX INT8 export failed ({e}); falling back to dynamic quant.")

        # ── Strategy 3: Dynamic quant — minimal compression, but always works ─
        logger.warning(
            "quantise_dynamic: StudentFaultCNN has only 2 Linear layers; "
            "dynamic INT8 will achieve <5% size reduction. "
            "Pass a calibration_loader for static quantisation, or install "
            "onnx + onnxruntime for ONNX INT8 export."
        )
        quantised = torch.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
        torch.save(quantised.state_dict(), path)
        logger.info(f"Dynamic INT8 quantised model saved (Linear-only): {path}")
        return quantised

    def export_onnx(self, model, input_shape, path="outputs/models/m10_student.onnx"):
        """Export model to ONNX for runtime-agnostic edge inference."""
        model.eval().cpu()
        dummy_input = torch.randn(*input_shape)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.onnx.export(
            model, dummy_input, path,
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=11, export_params=True
        )
        logger.info(f"ONNX model exported: {path}")
        return path

    def benchmark(self, model, input_shape, n_runs=100):
        """Measure inference latency and estimate model size.

        input_shape must be the full 3-D tensor shape (batch, channels, length),
        e.g. (1, 1, 1024).  Both StudentFaultCNN and FaultCNN1D accept this
        directly; passing a 2-D shape caused shape errors in statically-quantised
        models whose fused Conv1d ops do not go through the unsqueeze() guard.
        """
        model.eval().cpu()

        # Ensure the dummy input is always 3-D: (batch, channels, length).
        # If the caller accidentally passes a 2-D shape (batch, length) we
        # promote it here so every model variant receives the correct tensor.
        if len(input_shape) == 2:
            input_shape = (input_shape[0], 1, input_shape[1])
        dummy = torch.randn(*input_shape)

        # Warm-up
        with torch.no_grad():
            for _ in range(10):
                model(dummy)

        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_runs):
                model(dummy)
        elapsed = (time.perf_counter() - start) / n_runs * 1000  # ms

        # Parameter count.
        # torch.quantization.convert() moves quantised weights into buffers,
        # so model.parameters() returns an empty iterator for static-quantised
        # models and n_params would be 0.  Fall back to counting elements in
        # state_dict() tensors, which always includes both params and buffers.
        n_params = sum(p.numel() for p in model.parameters())
        if n_params == 0:
            n_params = sum(v.numel() for v in model.state_dict().values()
                          if v.dtype in (torch.float32, torch.float16,
                                         torch.qint8, torch.quint8))

        return {"latency_ms": elapsed, "n_params": n_params}

    def compare_models(self, teacher, student, quantised, input_shape):
        """Side-by-side comparison of teacher, student, and quantised models."""
        logger.info("Benchmarking models for edge deployment...")
        results = {}
        for name, m in [("teacher", teacher), ("student", student), ("quantised", quantised)]:
            try:
                stats = self.benchmark(m, input_shape)
                results[name] = stats
                logger.info(f"{name:12s} | Params: {stats['n_params']:,} | Latency: {stats['latency_ms']:.2f} ms")
            except Exception as e:
                logger.warning(f"Could not benchmark {name}: {e}")
        return results


def run_m10(config, teacher_model=None, train_loader=None, val_loader=None, test_loader=None):
    from utils.data_utils import generate_bearing_fault_data
    from utils.plot_utils import save_plot
    from modules.m6_fault.cnn_1d import FaultCNN1D, FaultClassifierTrainer
    from torch.utils.data import TensorDataset, DataLoader, random_split
    import matplotlib.pyplot as plt

    logger.info("="*50)
    logger.info("MODULE 10: Edge Deployment (Distillation + Quantisation)")
    logger.info("="*50)

    cfg_edge = config["m10_edge"]
    cfg_fault = config["m6_fault"]

    if teacher_model is None:
        logger.info("Training teacher model for distillation...")
        # Fixed: use same n_samples_per_class=500 as M6 training.
        # M10 used 400 previously — different dataset size with same seed
        # creates structurally different splits, making benchmark comparisons misleading.
        X, y = generate_bearing_fault_data(n_samples_per_class=500)
        X_tensor = torch.tensor(X)
        y_tensor = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor)
        n = len(dataset)
        n_train, n_val = int(n * 0.7), int(n * 0.15)
        n_test = n - n_train - n_val
        train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test],
                                                  generator=torch.Generator().manual_seed(42))
        train_loader = DataLoader(train_ds, batch_size=cfg_fault["batch_size"], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=cfg_fault["batch_size"])
        test_loader = DataLoader(test_ds, batch_size=cfg_fault["batch_size"])

        teacher_trainer = FaultClassifierTrainer(cfg_fault, input_length=X.shape[1])
        teacher_trainer.fit(train_loader, val_loader)
        teacher_model = teacher_trainer.model
        input_length = X.shape[1]
    else:
        input_length = 1024  # Default

    # Student model
    num_classes = len(cfg_fault["fault_labels"])
    student_model = StudentFaultCNN(input_length=input_length, num_classes=num_classes)

    logger.info(f"Teacher params: {sum(p.numel() for p in teacher_model.parameters()):,}")
    logger.info(f"Student params: {sum(p.numel() for p in student_model.parameters()):,}")

    # Distillation
    distiller = KnowledgeDistiller(cfg_edge, teacher_model, student_model)
    student_trained = distiller.train(train_loader, val_loader)

    # Evaluate student vs teacher
    def get_accuracy(model, loader, device="cpu"):
        model.eval().to(device)
        correct, total = 0, 0
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(device), y_b.long().to(device)
                pred = model(X_b).argmax(1)
                correct += (pred == y_b).sum().item()
                total += len(y_b)
        return correct / total

    teacher_acc = get_accuracy(teacher_model, test_loader)
    student_acc = get_accuracy(student_trained, test_loader)
    logger.info(f"Teacher accuracy: {teacher_acc:.3f} | Student accuracy: {student_acc:.3f}")

    # Quantisation — pass val_loader as calibration data for static quant
    compressor = ModelCompressor(cfg_edge)
    quantised = compressor.quantise_dynamic(student_trained, calibration_loader=val_loader)

    # ONNX export
    try:
        onnx_path = compressor.export_onnx(student_trained, input_shape=(1, 1, input_length))
    except Exception as e:
        logger.warning(f"ONNX export failed (may need onnx installed): {e}")
        onnx_path = None

    # Benchmark — use 3-D shape (batch, channels, length) so every model
    # variant (teacher, student, static-quantised) receives the correct tensor.
    input_shape = (1, 1, input_length)
    benchmark_results = compressor.compare_models(teacher_model, student_trained, quantised, input_shape)

    # Save comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = ["Teacher", "Student", "Quantised"]
    # Re-use the benchmark param counts (handles quantised buffers correctly)
    params = [benchmark_results.get(k.lower(), {}).get("n_params",
              sum(p.numel() for p in m.parameters()))
              for k, m in zip(names, [teacher_model, student_trained, quantised])]
    latencies = [benchmark_results.get(k.lower(), {}).get("latency_ms", 0)
                 for k in names]
    colors = ["#534AB7", "#1D9E75", "#D85A30"]

    axes[0].bar(names, params, color=colors, alpha=0.85, edgecolor="white")
    axes[0].set_title("M10: Parameter Count"); axes[0].set_ylabel("Parameters")
    for i, v in enumerate(params):
        axes[0].text(i, v * 1.01, f"{v:,}", ha="center", fontsize=9)

    axes[1].bar(names, latencies, color=colors, alpha=0.85, edgecolor="white")
    axes[1].set_title("M10: Inference Latency (ms)"); axes[1].set_ylabel("Latency (ms)")
    for i, v in enumerate(latencies):
        axes[1].text(i, v * 1.01, f"{v:.2f}ms", ha="center", fontsize=9)

    plt.suptitle("Edge Deployment Comparison", fontweight="bold")
    plt.tight_layout()
    save_plot(fig, "m10_edge_comparison.png")

    torch.save(student_trained.state_dict(), "outputs/models/m10_student_final.pt")

    metrics = {
        "teacher_accuracy": teacher_acc,
        "student_accuracy": student_acc,
        "accuracy_retention": student_acc / teacher_acc,
        "param_compression": params[0] / max(params[1], 1),
        "onnx_path": onnx_path
    }
    logger.info(f"M10 complete. Compression: {metrics['param_compression']:.1f}x, "
                f"Accuracy retained: {metrics['accuracy_retention']*100:.1f}%\n")
    return student_trained, quantised, metrics