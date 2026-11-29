# 启动默认演示（模拟模型）：API 8000 / 界面 8501
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "未找到 .venv，请先在项目根目录执行：python -m venv .venv 和 pip install -r requirements.txt"
    exit 1
}
Write-Host "启动模拟模型演示（离线、可重复）："
Write-Host "  接口文档  http://127.0.0.1:8000/docs"
Write-Host "  演示界面  http://localhost:8501"
Start-Process -FilePath $py -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $root
Start-Sleep -Seconds 2
Start-Process -FilePath $py -ArgumentList "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless", "true", "--server.port", "8501" -WorkingDirectory $root
Write-Host "已启动两个进程；关闭对应窗口或结束 python 进程即可停止。"
