"""
modules/m6_fault/cnn_1d.py
M6 - Fault Classification using 1D CNN
Classifies fault types directly from raw vibration waveforms.
Normal / Bearing Wear / Imbalance / Misalignment
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import os
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger("M6_Fault")


class Conv1DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dropout=0.3):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.pool(F.relu(self.bn(self.conv(x)))))


class FaultCNN1D(nn.Module):
    """
    1D CNN for vibration signal fault classification.
    Stacked conv blocks extract local frequency patterns at multiple scales,
    followed by global average pooling and a classification head.
    """

    def __init__(self, input_length, num_classes, filters, kernel_sizes, dropout=0.3):
        super().__init__()
        layers = []
        in_ch = 1
        current_len = input_length

        for out_ch, ks in zip(filters, kernel_sizes):
            layers.append(Conv1DBlock(in_ch, out_ch, ks, dropout))
            in_ch = out_ch
            current_len = current_len // 2

        self.conv_layers = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(in_ch, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, length)
        features = self.conv_layers(x)
        pooled = self.global_pool(features).squeeze(-1)
        return self.classifier(pooled)


class FaultClassifierTrainer:
    def __init__(self, config, input_length, device=None):
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fault_labels = config.get("fault_labels", ["Normal", "Bearing_Wear", "Imbalance", "Misalignment"])
        num_classes = len(self.fault_labels)

        self.model = FaultCNN1D(
            input_length=input_length,
            num_classes=num_classes,
            filters=config["filters"],
            kernel_sizes=config["kernel_sizes"],
            dropout=config["dropout"]
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["learning_rate"])
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config["epochs"])
        self.criterion = nn.CrossEntropyLoss()
        self.train_losses, self.val_losses = [], []
        self.train_accs, self.val_accs = [], []

    def _run_epoch(self, loader, train=True):
        self.model.train() if train else self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        ctx = torch.enable_grad() if train else torch.no_grad()

        with ctx:
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.long().to(self.device)
                if train:
                    self.optimizer.zero_grad()
                logits = self.model(X_b)
                loss = self.criterion(logits, y_b)
                if train:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                total_loss += loss.item()
                correct += (logits.argmax(1) == y_b).sum().item()
                total += len(y_b)

        return total_loss / len(loader), correct / total

    def fit(self, train_loader, val_loader):
        logger.info(f"Training 1D CNN on {self.device}...")
        epochs = self.config["epochs"]

        best_val_loss = float("inf")
        best_state = None

        for epoch in range(epochs):
            tr_loss, tr_acc = self._run_epoch(train_loader, train=True)
            val_loss, val_acc = self._run_epoch(val_loader, train=False)
            self.scheduler.step()
            self.train_losses.append(tr_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(tr_acc)
            self.val_accs.append(val_acc)

            # Save best-state checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                import copy
                best_state = copy.deepcopy(self.model.state_dict())

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{epochs}] "
                            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.3f} | "
                            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f}")

        # Restore best weights before evaluation / saving
        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info(f"Restored best model (val_loss={best_val_loss:.4f})")

    def predict(self, loader):
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b = X_b.to(self.device)
                logits = self.model(X_b)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = logits.argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y_b.numpy())
                all_probs.extend(probs)
        return np.array(all_preds), np.array(all_labels), np.array(all_probs)

    def evaluate(self, loader):
        preds, labels, probs = self.predict(loader)
        cm = confusion_matrix(labels, preds)
        print("\nFault Classification Report (M6):")
        print(classification_report(labels, preds, target_names=self.fault_labels))
        accuracy = (preds == labels).mean()
        logger.info(f"M6 Test Accuracy: {accuracy:.3f}")
        return {"accuracy": accuracy, "confusion_matrix": cm}

    def save(self, path="outputs/models/m6_cnn1d_fault.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "config": self.config,
            "fault_labels": self.fault_labels
        }, path)
        logger.info(f"M6 model saved to {path}")


def run_m6(config):
    from utils.data_utils import generate_bearing_fault_data
    from utils.plot_utils import plot_confusion_matrix, plot_training_curves, save_plot
    from torch.utils.data import TensorDataset, DataLoader, random_split

    logger.info("="*50)
    logger.info("MODULE 6: Fault Classification (1D CNN)")
    logger.info("="*50)

    cfg = config["m6_fault"]
    X, y = generate_bearing_fault_data(n_samples_per_class=500)
    logger.info(f"Dataset: {X.shape}, classes: {np.unique(y)}")

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)

    n_total = len(dataset)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)
    n_test = n_total - n_train - n_val
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test],
                                              generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"])

    trainer = FaultClassifierTrainer(cfg, input_length=X.shape[1])
    trainer.fit(train_loader, val_loader)
    metrics = trainer.evaluate(test_loader)

    fig1 = plot_confusion_matrix(metrics["confusion_matrix"],
                                  cfg["fault_labels"], "M6: Fault Classification")
    save_plot(fig1, "m6_confusion_matrix.png")

    fig2 = plot_training_curves(trainer.train_losses, trainer.val_losses, "M6: CNN Training")
    save_plot(fig2, "m6_training_curves.png")

    trainer.save()
    logger.info(f"M6 complete. Accuracy: {metrics['accuracy']:.3f}\n")
    return trainer, metrics