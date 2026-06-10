# ml_dashboard

Real-time training visualization for MCI-Voice research pipelines, powered by [wandb](https://wandb.ai).

Accessible from any device (phone, laptop, browser) while training runs on a remote GPU.

---

## What this repo does

`ml_monitor` is a thin, **optional** wrapper around wandb. It plugs into:

- `MCIVoice_multilingual` — CAF-LoRA and WISF trainers
- `WhisperMJT` — encoder-only and decoder-only trainers

Once connected, you can see in the wandb dashboard:

- Live loss curves (train + val) updating each epoch
- Val macro-F1 per epoch
- GPU utilization, memory, and temperature (automatic — no extra code)
- Final test results per trial
- Hyperparameter config for every run
- All runs grouped by architecture + dataset

**If ml_monitor is not installed, or if wandb fails for any reason, training continues exactly as before. Nothing breaks.**

---

## Design principle: zero-risk integration

Every trainer imports ml_monitor with a silent fallback:

```python
try:
    from ml_monitor import TrainingLogger
except ImportError:
    TrainingLogger = None
```

And only uses the logger if it is not None:

```python
if self.logger is not None:
    self.logger.log_epoch({"train/loss": loss, "val/f1_macro": f1}, epoch=epoch)
```

This means:
- On a machine without ml_monitor installed → logger is None → training runs normally
- If wandb.init() fails (no API key, no internet) → TrainingLogger silently disables itself → training runs normally
- You can always pass `disabled=True` to TrainingLogger for a dry run

**The existing training pipeline is never modified to require ml_monitor.**

---

## Repository structure

```
ml_dashboard/
├── ml_monitor/
│   ├── __init__.py        # exposes TrainingLogger
│   └── logger.py          # TrainingLogger class (wandb wrapper)
├── examples/
│   └── caf_integration.py # annotated example showing how to wire logger into a trainer
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## One-time setup (on Columbia GPU or any training machine)

### 1. Install ml_monitor

```bash
pip install git+https://github.com/EdChang716/ml_dashboard.git
```

Or inside a venv (recommended for MCIVoice_multilingual):

```bash
source /workspace/MCIVoice_multilingual/.venv/bin/activate
pip install git+https://github.com/EdChang716/ml_dashboard.git
```

### 2. Create a wandb account

Go to https://wandb.ai and sign up (free tier is sufficient).

### 3. Log in on the GPU machine

```bash
wandb login
# paste your API key when prompted
# key is stored in ~/.netrc — you only do this once per machine
```

Verify it works:

```bash
python -c "import wandb; print(wandb.__version__)"
```

---

## How trainers are already wired (status as of Jun 2026)

The following trainers already have logger support built in. No further changes are needed to the trainer files themselves.

| Repo | File | Status |
|------|------|--------|
| MCIVoice_multilingual | `trainer.py` | `logger=None` param in `__init__`, logs each epoch in `train_and_evaluate()` |
| WhisperMJT | `trainer.py` | `attach_logger()` method, logs each epoch in `train()` |
| WhisperMJT | `trainer_enc.py` | same as trainer.py |

---

## Next step: wire logger into the runner scripts

The trainers accept a logger, but the orchestrator scripts that launch top-N trials need to **create** and **pass** the logger. This is the remaining integration work.

### For `MCIVoice_multilingual/run_gpu_wisf.py` (WISF top-N phase)

Find where `Trainer(config=cfg, ...)` is called for each top-N trial and add:

```python
try:
    from ml_monitor import TrainingLogger
    logger = TrainingLogger(
        project="mci-voice",
        run_name=f"WISF-{dataset}-top{rank}-seed{seed}",
        config={
            "architecture": "WISF",
            "dataset":      dataset,
            "seed":         seed,
            "trial_rank":   rank,
            **trial_hparams,          # the dict of sampled hyperparams
        },
        tags=["WISF", dataset, "top-N"],
    )
except Exception:
    logger = None

trainer = Trainer(config=cfg, ..., logger=logger)
# ... run training ...
if logger is not None:
    logger.log_results({"test/f1_macro": test_f1, "test/auc": test_auc})
    logger.finish()
```

### For `MCIVoice_multilingual/paper_pipeline/run_paper_caf.py` (CAF top-N phase)

Same pattern, change the tags:

```python
logger = TrainingLogger(
    project="mci-voice",
    run_name=f"CAF-{dataset}-top{rank}-seed{seed}",
    config={"architecture": "CAF", "dataset": dataset, "seed": seed, **trial_hparams},
    tags=["CAF", dataset, "top-N"],
)
```

### For `WhisperMJT` runners

The WhisperMJT trainers use `attach_logger()` instead of a constructor param:

```python
trainer = Trainer(model=model, optimizer=opt, ...)
try:
    from ml_monitor import TrainingLogger
    logger = TrainingLogger(
        project="mci-voice",
        run_name=f"Enc-{dataset}-seed{seed}",
        config={"architecture": "encoder", "dataset": dataset, "seed": seed},
        tags=["encoder", dataset],
    )
    trainer.attach_logger(logger)
except Exception:
    pass
```

---

## Viewing the dashboard

Once training is running with a logger attached:

1. Go to https://wandb.ai → your project `mci-voice`
2. All runs appear automatically — grouped by architecture and dataset
3. Click any run to see live loss curves, F1, GPU stats
4. Use the **Table** view to compare hyperparams across trials
5. Works on phone browser too — bookmark the project URL

---

## TrainingLogger API reference

```python
from ml_monitor import TrainingLogger

# Create a run
logger = TrainingLogger(
    project="mci-voice",          # wandb project name
    run_name="CAF-Delaware-t3",   # human-readable run name
    config={"lr": 1e-4, ...},     # hyperparams — shown in wandb table
    tags=["CAF", "Delaware"],     # filter by tag in UI
    notes="optional free text",
    disabled=False,               # set True to skip wandb entirely
)

# Log metrics during training (call every N steps)
logger.log({"train/loss": 0.42, "train/lr": 1e-4}, step=global_step)

# Log at end of each epoch
logger.log_epoch({"val/f1_macro": 0.81, "val/loss": 0.38}, epoch=3)

# Log final test results once after training
logger.log_results({"test/f1_macro": 0.85, "test/auc": 0.88})

# Send an alert (shows as notification in wandb UI)
logger.alert(title="Trial crashed", text=str(exception), level="ERROR")

# Always call finish() — or use as context manager
logger.finish()

# Context manager — auto-calls finish(exit_code=1) on exception
with TrainingLogger(...) as logger:
    train(logger=logger)
```

---

## Troubleshooting

**Training crashes after adding logger**
The logger wraps every wandb call in try/except, so it should never crash training. If it does, pass `disabled=True` to skip wandb and file a bug.

**"wandb: ERROR api_key not configured"**
Run `wandb login` on the training machine and paste your API key.

**Runs not appearing in wandb**
Check that `WANDB_MODE` is not set to `offline` or `disabled` in the shell environment.

**I don't want wandb for a specific run**
Pass `disabled=True` to TrainingLogger, or simply don't create a logger — the trainer handles `logger=None` gracefully.
