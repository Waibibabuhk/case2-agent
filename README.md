# Case 2 Agent — Usage & Testing Guide

This README only covers how to run and test the project. All paths are relative to
`case2-agent/`.

## 1. Requirements

- Python 3.13
- Windows PowerShell (the provided helper scripts use PowerShell)
- Dependencies (FastAPI, Pydantic v2, LangGraph, Streamlit, pytest, etc.):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The virtual environment is already created in the delivered folder (`.venv`); you can use
it directly.

## 2. Run the demo (default: offline mock LLM)

```powershell
# One command: API on port 8000 + Streamlit UI on port 8501
.\scripts\start_demo.ps1
```

Or start the two services manually:

```powershell
# Terminal A: API
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal B: UI
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.port 8501
```

- UI: <http://localhost:8501>
- API documentation: <http://localhost:8000/docs>
- Health check: `GET http://127.0.0.1:8000/healthz`
- LLM status: `GET http://127.0.0.1:8000/llm/health`

In the UI, use the **“🎬 一键演示”** button to run the whole flow, or follow the three
tabs: status dashboard → recommendations and approval → decision log and Q&A.

### Demo reset

Mock write operations update an in-process override, so reset the demo state before
repeating the same material:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/dev/reset
```

The UI sidebar also provides a **“重置演示数据”** button.

## 3. Run with a real local LLM (optional)

The default configuration uses a deterministic mock LLM. To use a real local model,
choose one of the following.

### 3.1 Ollama (OpenAI-compatible endpoint)

```powershell
ollama pull qwen2.5:3b
.\scripts\start_with_ollama.ps1
```

### 3.2 LM Studio (OpenAI-compatible endpoint)

```powershell
# LM Studio must have the model downloaded; default model is r1-14b
.\scripts\start_with_lmstudio.ps1
# optional: -Model qwen3-14b
```

Both scripts start the API on port **8001** and the UI on port **8502**.

If you prefer environment variables manually:

```powershell
$env:CASE2_LLM_PROVIDER='openai_compatible'   # or 'lmstudio'
$env:CASE2_LLM_BASE_URL='http://127.0.0.1:11434/v1'
$env:CASE2_LLM_MODEL='qwen2.5:3b'
$env:LLM_API_KEY='ollama'
$env:CASE2_LLM_TIMEOUT_SEC='180'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8001
$env:CASE2_API_URL='http://127.0.0.1:8001'
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.port 8502
```

If the model endpoint is unavailable, the agent automatically falls back to the rule
engine, so the demo still completes.

## 4. Run tests

```powershell
# Full automated test suite (rules, gateway, approval, LLM guardrails, API, runtime flows)
.\.venv\Scripts\python.exe -m pytest -q

# End-to-end API smoke test (8-step demo flow, 23 checks)
.\.venv\Scripts\python.exe scripts\smoke_api.py

# Branch smoke test (reject / escalate / cancel / retry / fallback / manual review, 14 checks)
.\.venv\Scripts\python.exe scripts\smoke_branches.py

# Integration smoke test (diagnose → select → approve → execute → verify)
.\.venv\Scripts\python.exe scripts\smoke_integration.py
```

Optional tests against real local models are skipped by default. Enable them with:

```powershell
$env:CASE2_TEST_OLLAMA='1'        # requires Ollama + qwen2.5:3b
$env:CASE2_TEST_LMSTUDIO='1'      # requires LM Studio + r1-14b
.\.venv\Scripts\python.exe -m pytest tests\test_real_llm_optional.py tests\test_lmstudio_optional.py -q
```

## 5. Useful API calls

```powershell
# Run a diagnosis synchronously and get the full state
$run = Invoke-RestMethod -Method Post http://127.0.0.1:8000/agent/run `
  -ContentType 'application/json' -Body '{"material_id":"MAT-001","sync":true}'
$trace = $run.trace_id

# Query the agent state
Invoke-RestMethod "http://127.0.0.1:8000/agent/$trace"

# Select a recommendation, then approve the write request
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/agent/$trace/select" `
  -ContentType 'application/json' -Body '{"rec_id":"R-001"}'
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/approval/<request_id>/approve" `
  -ContentType 'application/json' -Body '{"approver":"tester"}'

# Audit log and read-only follow-up question
Invoke-RestMethod "http://127.0.0.1:8000/audit/$trace"
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/audit/$trace/ask" `
  -ContentType 'application/json' -Body '{"question":"why is planned_vs_physical high?"}'
```

## 6. Data and output locations

- `mock_data/` — mock ERP/WMS/MES/SRM data, master data and mock LLM templates.
- `data/` — created automatically at runtime (SQLite database, JSONL audit mirror);
  safe to delete when the services are stopped.
- `tests/fixtures/example_trace.json` — exported example trace used by the
  example-trace consistency test.

## 7. Troubleshooting

- **Port already in use**: stop the previous `python` processes or change `--port`.
- **UI cannot reach the API**: check `CASE2_API_URL` (default `http://127.0.0.1:8000`)
  and that the API process is running.
- **Real model is slow or unavailable**: the agent falls back to rules automatically;
  increase `CASE2_LLM_TIMEOUT_SEC` for slow local models.
- **Repeated demo does not show the same conflicts**: call `POST /dev/reset` first.
