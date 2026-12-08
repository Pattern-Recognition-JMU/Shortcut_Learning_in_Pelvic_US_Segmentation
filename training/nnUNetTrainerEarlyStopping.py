import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerEarlyStopping(nnUNetTrainer):
    """
    nnU-Net trainer with simple early stopping.

    Stops training if validation EMA foreground Dice does not improve
    for `es_patience` epochs after `es_min_epochs`.
    """

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)

        self.es_patience = 100
        self.es_min_epochs = 250
        self.es_min_delta = 1e-4

        self.es_best_metric = -np.inf
        self.es_epochs_without_improvement = 0

    def run_training(self):
        self.on_train_start()

        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()

            self.on_train_epoch_start()
            train_outputs = []
            for batch_id in range(self.num_iterations_per_epoch):
                train_outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(train_outputs)

            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(val_outputs)

            self.on_epoch_end()

            # nnU-Net logs EMA foreground Dice after validation.
            try:
                current_metric = self.logger.get_value("ema_fg_dice", step=-1)
                if current_metric is None:
                    current_metric = self.logger.get_value("mean_fg_dice", step=-1)
                current_metric = float(current_metric)
            except Exception:
                current_metric = float(self.logger.get_value("mean_fg_dice", step=-1))

            finished_epoch = self.current_epoch

            if current_metric > self.es_best_metric + self.es_min_delta:
                self.es_best_metric = current_metric
                self.es_epochs_without_improvement = 0
            else:
                self.es_epochs_without_improvement += 1

            self.print_to_log_file(
                f"EarlyStopping: epoch={finished_epoch}, "
                f"metric={current_metric:.6f}, "
                f"best={self.es_best_metric:.6f}, "
                f"no_improvement={self.es_epochs_without_improvement}/{self.es_patience}, "
                f"min_epochs={self.es_min_epochs}"
            )

            if (
                finished_epoch >= self.es_min_epochs
                and self.es_epochs_without_improvement >= self.es_patience
            ):
                self.print_to_log_file(
                    f"Early stopping triggered at epoch {finished_epoch}. "
                    f"Best metric: {self.es_best_metric:.6f}"
                )
                break

        self.on_train_end()
