# 用 LM Studio 本地模型启动演示：API 8001 / 界面 8502
# 默认模型 r1-14b（DeepSeek-R1-Distill-Qwen-14B），可传参覆盖：.\scripts\start_with_lmstudio.ps1 -Model qwen3-14b
param(
    [string]$Model = "r1-14b",
    [int]$ContextLength = 8192,
    [int]$ApiPort = 8001,
    [int]$UiPort = 8502
)
$ErrorActionPreference = "Stop"

# DSH 等代理环境会设置 ELECTRON_RUN_AS_NODE=1，会让 LM Studio 被当成 Node 启动后立即退出，
# 这里先清掉该变量，保证 GUI / 本地服务能正常起来。
Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "未找到 .venv，请先在项目根目录执行：python -m venv .venv 和 pip install -r requirements.txt"
    exit 1
}

# 1) 找到 LM Studio 的 lms 命令行
$lms = Join-Path $env:USERPROFILE ".lmstudio\bin\lms.exe"
if (-not (Test-Path $lms)) {
    $cmd = Get-Command lms -ErrorAction SilentlyContinue
    if ($cmd) { $lms = $cmd.Source } else {
        Write-Error "未找到 LM Studio 的 lms 命令行工具，请先安装 LM Studio 并在应用内启用命令行工具"
        exit 1
    }
}

# 2) 确保 LM Studio 本地服务在 1234 端口运行（必要时自动拉起 LM Studio 应用）
$listening = Get-NetTCPConnection -LocalPort 1234 -State Listen -ErrorAction SilentlyContinue
if (-not $listening) {
    Write-Host "LM Studio 本地服务未运行，尝试启动..."
    try { & $lms server start | Out-Null } catch { }
    Start-Sleep -Seconds 3
    $listening = Get-NetTCPConnection -LocalPort 1234 -State Listen -ErrorAction SilentlyContinue
}
if (-not $listening) {
    $appExe = "C:\Program Files\LM Studio\LM Studio.exe"
    if (Test-Path $appExe) {
        Write-Host "启动 LM Studio 应用（首次启动约 20~30 秒）..."
        Start-Process -FilePath $appExe
        Start-Sleep -Seconds 25
        try { & $lms server start | Out-Null } catch { }
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Seconds 1
            $listening = Get-NetTCPConnection -LocalPort 1234 -State Listen -ErrorAction SilentlyContinue
            if ($listening) { break }
        }
    }
}
if (-not $listening) {
    Write-Error "LM Studio 本地服务启动失败：请手动打开 LM Studio，并在 Developer 页面开启本地服务（端口 1234）"
    exit 1
}

# 3) 检查模型是否已下载
$installed = & $lms ls 2>$null | Select-String -Pattern ([regex]::Escape($Model))
if (-not $installed) {
    Write-Warning "LM Studio 中没有找到模型 $Model，请先在 LM Studio 内下载（可用：r1-14b / qwen3-14b 等）"
    exit 1
}

# 4) 预加载模型并设置上下文长度（避免 API 请求时因默认上下文过小而失败）
$loaded = & $lms ps 2>$null | Select-String -Pattern ([regex]::Escape($Model))
if (-not $loaded) {
    Write-Host "预加载模型 $Model（上下文 $ContextLength，首次加载约 60~90 秒）..."
    & $lms load $Model --context-length $ContextLength -y | Out-Null
}

# 5) 配置真实模型（LM Studio 的 OpenAI 兼容端点）
$env:CASE2_LLM_PROVIDER = "lmstudio"
$env:CASE2_LLM_BASE_URL = "http://127.0.0.1:1234/v1"
$env:CASE2_LLM_MODEL = $Model
$env:CASE2_LLM_TIMEOUT_SEC = "900"
$env:CASE2_LLM_MAX_TOKENS = "4000"
$env:CASE2_DB_PATH = Join-Path $root "data\lmstudio.db"
$env:CASE2_API_URL = "http://127.0.0.1:$ApiPort"

Write-Host "启动 LM Studio 真实模型演示（$Model）："
Write-Host "  接口文档  http://127.0.0.1:$ApiPort/docs"
Write-Host "  演示界面  http://localhost:$UiPort"
Write-Host "  （默认模拟演示仍可用：.\scripts\start_demo.ps1，端口 8000/8501）"
if ($Model -match 'r1') {
    Write-Host "  提示：R1 是推理型模型，本机 8GB 显存下每次推理约 1~10 分钟，仅建议用于验证真实生成能力。"
}
Start-Process -FilePath $py -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$ApiPort" -WorkingDirectory $root
Start-Sleep -Seconds 2
Start-Process -FilePath $py -ArgumentList "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless", "true", "--server.port", "$UiPort" -WorkingDirectory $root
Write-Host "已启动两个进程；关闭对应窗口或结束 python 进程即可停止。"
