# 用真实本地模型（Ollama）启动演示：API 8001 / 界面 8502
# 默认模型 qwen2.5:3b，可传参覆盖：.\scripts\start_with_ollama.ps1 -Model qwen2.5:7b
param(
    [string]$Model = "qwen2.5:3b",
    [int]$ApiPort = 8001,
    [int]$UiPort = 8502
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "未找到 .venv，请先在项目根目录执行：python -m venv .venv 和 pip install -r requirements.txt"
    exit 1
}

$ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
if (-not (Test-Path $ollama)) { $ollama = "ollama" }

# 1) 确保 Ollama 服务在跑
$listening = Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue
if (-not $listening) {
    Write-Host "Ollama 未运行，正在后台启动..."
    Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 4
}

# 2) 确保模型已拉取
$installed = & $ollama list 2>$null | Select-String -Pattern ([regex]::Escape($Model))
if (-not $installed) {
    Write-Host "模型 $Model 未安装，开始拉取（首次约 2GB，请耐心等待）..."
    & $ollama pull $Model
}

# 3) 配置真实模型（OpenAI 兼容端点）
$env:CASE2_LLM_PROVIDER = "openai_compatible"
$env:CASE2_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:CASE2_LLM_MODEL = $Model
$env:LLM_API_KEY = "ollama"
$env:CASE2_LLM_TIMEOUT_SEC = "180"
$env:CASE2_LLM_MAX_TOKENS = "2000"
$env:CASE2_DB_PATH = Join-Path $root "data\real_llm.db"
$env:CASE2_API_URL = "http://127.0.0.1:$ApiPort"

Write-Host "启动真实模型演示（Ollama + $Model）："
Write-Host "  接口文档  http://127.0.0.1:$ApiPort/docs"
Write-Host "  演示界面  http://localhost:$UiPort"
Write-Host "  （默认模拟演示仍可用：.\scripts\start_demo.ps1，端口 8000/8501）"
Start-Process -FilePath $py -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$ApiPort" -WorkingDirectory $root
Start-Sleep -Seconds 2
Start-Process -FilePath $py -ArgumentList "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless", "true", "--server.port", "$UiPort" -WorkingDirectory $root
Write-Host "已启动两个进程；关闭对应窗口或结束 python 进程即可停止。"
