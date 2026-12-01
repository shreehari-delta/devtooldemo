# CausalGate API Reference

Base URL (development): `http://127.0.0.1:8000`

Every response includes `X-Request-ID`. Errors follow a uniform schema:
```json
{
  "error_code": "VALIDATION_ERROR",
  "message": "...",
  "request_id": "...",
  "recoverable": true,
  "stage": "input_validation",
  "details": {}
}
```

## Endpoints

- `GET /api/health` — Readiness, active model, DB health, mandatory warning.
- `GET /api/system/status` — Parser probe, model registry states, SHA-256 integrity verification, SQLite status, dataset status, CPU/RAM metrics.
- `GET /api/models` — Registered models, exact parameter counts, checkpoint sizes, training status, epoch histories.
- `GET /api/dataset/status` — Data quality report and leakage-free split summary.
- `GET /api/presets` — Six illustrative C/C++ examples (with provenance and vulnerable/fixed pairs).
- `POST /api/audit` — Full parse + graph + inference + explanation + metadata history insert.
- `POST /api/stress-test` — Apply and validate a benign transformation and compare predictions + `alpha_c`/`alpha_s`.
- `POST /api/patchflip` — Compare vulnerable vs fixed C/C++ code on the same model.
- `POST /api/redteam` — Run bounded defensive search (depth <= 10) for benign verdict flips.
- `GET /api/threshold?model_name=causalgate&alpha=0.05` — Query split-conformal threshold and observed FAR.
- `GET /api/metrics` — Load all saved JSON artifacts from `results/`.
- `POST /api/experiments/run` — Run bounded `cpu_benchmark` or `calibrate` experiments.
- `GET /api/history` & `GET /api/history/export` — Search/filter/export audit metadata (source omitted by default).
- `DELETE /api/history/{audit_id}` — Remove an audit record.
