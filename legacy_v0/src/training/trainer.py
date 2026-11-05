import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        class_weights,
        device,
        lr=1e-3,
        max_epochs=50,
        patience=7
    ):

        self.model = model.to(device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device

        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device)
        )

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr
        )

        self.max_epochs = max_epochs
        self.patience = patience

        self.history = {
            "train_loss": [],
            "val_loss": []
        }

        self.best_val_loss = float("inf")
        self.best_epoch = 0

    # --------------------------------------------------------
    # Train one epoch
    # --------------------------------------------------------

    def train_epoch(self):

        self.model.train()

        total_loss = 0.0
        total_examples = 0

        for batch in self.train_loader:

            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()

            logits = self.model(images)

            loss = self.criterion(
                logits,
                labels
            )

            loss.backward()

            self.optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_examples += batch_size

        return total_loss / total_examples

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    @torch.no_grad()
    def validate(self):

        self.model.eval()

        total_loss = 0.0
        total_examples = 0

        for batch in self.val_loader:

            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            logits = self.model(images)

            loss = self.criterion(
                logits,
                labels
            )

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_examples += batch_size

        return total_loss / total_examples

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    def fit(self):

        patience_counter = 0

        best_state = None

        for epoch in range(1, self.max_epochs + 1):

            train_loss = self.train_epoch()

            val_loss = self.validate()

            self.history["train_loss"].append(
                train_loss
            )

            self.history["val_loss"].append(
                val_loss
            )

            print(
                f"Epoch {epoch:02d}/{self.max_epochs} "
                f"| train={train_loss:.5f} "
                f"| val={val_loss:.5f}"
            )

            # --------------------------------------------
            # Best checkpoint
            # --------------------------------------------

            if val_loss < self.best_val_loss:

                self.best_val_loss = val_loss
                self.best_epoch = epoch

                best_state = copy.deepcopy(
                    self.model.state_dict()
                )

                patience_counter = 0

            else:

                patience_counter += 1

            # --------------------------------------------
            # Early stopping
            # --------------------------------------------

            if patience_counter >= self.patience:

                print(
                    f"Early stopping at epoch {epoch}"
                )

                break

        # Restore best validation model.
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self.model

    # --------------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------------

    def save_checkpoint(
        self,
        output_dir,
        representation_name,
        seed
    ):

        os.makedirs(output_dir, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "representation": representation_name,
            "seed": seed
        }

        torch.save(
            checkpoint,
            os.path.join(
                output_dir,
                "best.pt"
            )
        )

        with open(
            os.path.join(
                output_dir,
                "history.json"
            ),
            "w"
        ) as f:

            json.dump(
                self.history,
                f,
                indent=2
            )