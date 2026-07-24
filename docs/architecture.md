# Architecture

```text
order events → validated warehouse extract → point-in-time RFM table
                                              ↓
                               train/calibrate/evaluate
                                              ↓
                                    versioned artifact
                                              ↓
client → authenticated gateway → FastAPI → validation → probability + reasons
                                              ↓
                                logs/metrics (no raw PII)
```

Training and serving share `FEATURE_COLUMNS`, preventing silent feature-order drift. A production pipeline should add a feature registry, artifact checksum/signature, time-based backtests, model registry approval, shadow deployment, and rollback alias.
