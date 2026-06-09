"""Example: how to drop TrainingLogger into MCIVoice_multilingual's trainer.py.

This is NOT a runnable script — it shows the 5 lines you need to add.
The actual integration goes into trainer.py in each repo.
"""

# ── Step 1: import at top of trainer.py ──────────────────────────────────────
from ml_monitor import TrainingLogger

# ── Step 2: create logger at start of training (e.g. in Trainer.__init__ or train()) ──
logger = TrainingLogger(
    project="mci-voice",           # one project for all architectures
    run_name="CAF-Delaware-t012-seed42",
    config={
        "architecture": "CAF",
        "dataset":      "Delaware",
        "lr":           1e-4,
        "lora_r":       8,
        "seed":         42,
        "trial":        12,
    },
    tags=["CAF", "Delaware", "optuna-phase1"],
)

# ── Step 3: inside per-batch loop ────────────────────────────────────────────
# logger.log({"train/loss": loss.item(), "train/lr": scheduler.get_last_lr()[0]},
#            step=global_step)

# ── Step 4: end of each epoch ────────────────────────────────────────────────
# logger.log_epoch({"val/f1_macro": val_f1, "val/loss": val_loss}, epoch=epoch)

# ── Step 5: after training finishes ──────────────────────────────────────────
# logger.log_results({"test/f1_macro": test_f1, "test/auc": test_auc})
# logger.finish()

# ── Or use as a context manager to auto-finish on crash ──────────────────────
# with TrainingLogger(...) as logger:
#     for epoch in range(n_epochs):
#         ...
