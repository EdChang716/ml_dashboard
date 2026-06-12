"""TrainingLogger — thin wandb wrapper for MCI-Voice pipelines.

Usage:
    from ml_monitor import TrainingLogger

    logger = TrainingLogger(
        project="mci-voice",
        run_name="CAF-Delaware-trial1",
        config={"dataset": "Delaware", "architecture": "CAF", "lr": 1e-4},
        tags=["CAF", "Delaware", "optuna"],
    )

    # inside training loop
    logger.log({"train/loss": loss, "train/lr": lr}, step=global_step)

    # end of each epoch
    logger.log_epoch({"val/f1_macro": f1, "val/loss": val_loss}, epoch=epoch)

    # final test results
    logger.log_results({"test/f1_macro": 0.82, "test/auc": 0.91})

    logger.finish()

wandb automatically tracks GPU utilisation, memory, and temperature —
no extra code needed for those.
"""
from __future__ import annotations

import os
from typing import Any


class TrainingLogger:
    """Wraps wandb for unified experiment tracking across all training repos."""

    def __init__(
        self,
        project: str = "mci-voice",
        run_name: str | None = None,
        config: dict | None = None,
        tags: list[str] | None = None,
        group: str | None = None,
        notes: str | None = None,
        disabled: bool = False,
    ) -> None:
        """
        Args:
            project:   wandb project name (same across all repos → all runs in one place).
            run_name:  human-readable name, e.g. "CAF-Delaware-trial3-seed42".
            config:    hyperparams / metadata dict logged to wandb run config.
            tags:      list of tags, e.g. ["CAF", "Delaware", "optuna"].
            group:     group name — runs sharing it are collapsed into one group in
                       the wandb UI (e.g. the 3 seeds of one study → "Delaware-v11").
            notes:     free-text notes shown in wandb UI.
            disabled:  set True to skip wandb entirely (dry-run / testing).
        """
        self._disabled = disabled
        self._run = None

        if disabled:
            print("[ml_monitor] logging disabled (dry-run mode)")
            return

        try:
            import wandb
            self._run = wandb.init(
                project=project,
                name=run_name,
                config=config or {},
                tags=tags or [],
                group=group,
                notes=notes,
                # GPU metrics are captured automatically by wandb
            )
            print(f"[ml_monitor] wandb run: {self._run.url}")
        except Exception as e:
            print(f"[ml_monitor] wandb init failed ({e}), logging disabled.")
            self._disabled = True

    # ── Logging ──────────────────────────────────────────────────────────

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log a dict of metrics. Call every N steps inside the training loop."""
        if self._disabled or self._run is None:
            return
        try:
            import wandb
            self._run.log(metrics, step=step)
        except Exception as e:
            print(f"[ml_monitor] log error: {e}")

    def log_epoch(self, metrics: dict[str, Any], epoch: int) -> None:
        """Convenience wrapper — prefixes nothing, just logs with epoch as step."""
        self.log({"epoch": epoch, **metrics}, step=epoch)

    def log_results(self, metrics: dict[str, Any]) -> None:
        """Log final test-set results. Call once after training completes."""
        self.log({f"final/{k}": v for k, v in metrics.items()})

    # ── Alerts ───────────────────────────────────────────────────────────

    def alert(self, title: str, text: str, level: str = "INFO") -> None:
        """Send a wandb alert (shows as notification in wandb UI + optional email).

        level: "INFO" | "WARN" | "ERROR"
        """
        if self._disabled or self._run is None:
            return
        try:
            import wandb
            self._run.alert(title=title, text=text, level=level)
        except Exception as e:
            print(f"[ml_monitor] alert error: {e}")

    # ── Lifecycle ────────────────────────────────────────────────────────

    def finish(self, exit_code: int = 0) -> None:
        """Mark the run as finished. Always call this, even on exception."""
        if self._disabled or self._run is None:
            return
        try:
            import wandb
            self._run.finish(exit_code=exit_code)
        except Exception:
            pass

    def __enter__(self) -> "TrainingLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.finish(exit_code=1 if exc_type else 0)
