# CausalGate 90-Second Demonstration Script

> Ensure backend (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`) and frontend (`cd frontend && npm run dev`) are running. Everything runs **100% offline** using cached DiverseVul splits and SHA-256 verified weights.

1. **0:00–0:10 — Overview**: Open `http://localhost:5173`. Highlight the mandatory triage disclaimer, live SQLite/Tree-sitter/SHA-256 checkpoint status, and click **Start Audit**.
2. **0:10–0:25 — Vulnerable Preset & Graph**: Select **CWE-787: Out-of-bounds Write (strcpy)** and click **Run Audit**. Show the model probability, calibrated verdict, highlighted suspicious line (`strcpy`), and interactive Cytoscape AST+CFG+DFG graph. Click a high-importance node to sync with the Monaco line.
3. **0:25–0:40 — Explanation Drawer**: Open the **Explain** tab to inspect node/edge attribution scores (`Gradient x Input + alpha_c`) and top attributed lines alongside separate static KB CWE hints.
4. **0:40–0:55 — Benign Transformation Stress Test**: Switch to **Robustness**, pick `rename_local_vars`, and click **Run Stress Test**. Show `VALIDATED_AST`, original vs transformed probabilities, and `Δ alpha_c` vs `Δ alpha_s`.
5. **0:55–1:10 — Patch-Flip & Bounded Search**: Open **Patch-Flip** and click **Compare Vulnerable vs Fixed** to show the probability drop on `snprintf`. Switch to **Red-Team**, set depth `K=5`, and run bounded search.
6. **1:10–1:20 — Efficiency & Risk Dial**: Open **Efficiency** (exact parameters and measured 1T/4T CPU p50/p95 latency) and **Risk Dial** (conformal threshold vs alpha).
7. **1:20–1:30 — Honest Failure Mode**: Load **Known Failure Case: Safe Guarded strcpy**, run audit, and open **Honesty** tab to discuss spurious API bias, intraprocedural limits, and conformal exchangeability caveats.
