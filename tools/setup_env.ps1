# LIV-001：在 A 机建两个独立 venv（不碰其他线程的环境）。
# 用法（PowerShell，在 livoice_ov 根目录）：
#   powershell -ExecutionPolicy Bypass -File tools\setup_env.ps1 [-Proxy http://proxy-dmz.intel.com:912] [-Only export|rt]
# 产物：.venv_export\  .venv_rt\  results\liv001_pip_export.txt  results\liv001_pip_rt.txt
param(
    [string]$Proxy = "",
    [string]$Only = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path results | Out-Null
# 显式指定 PyPI + 代理：本机 pip.ini 若指向失效镜像/代理（如 proxy-igk）也不受影响
$PipArgs = @("--index-url", "https://pypi.org/simple")
if ($Proxy) { $env:HTTPS_PROXY = $Proxy; $env:HTTP_PROXY = $Proxy; $PipArgs += @("--proxy", $Proxy) }
# NO_PROXY 要保留本机/内网，否则会吃掉本地流（见 intel 代理坑）
$env:NO_PROXY = "localhost,127.0.0.1,.intel.com"

# 找 Python 3.11（上游声明 3.11；不要用系统默认 3.13+）
$py = $null
try { & py -3.11 -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-3.11") } } catch {}
if (-not $py) { Write-Error "找不到 Python 3.11（py -3.11）。请先装 3.11（不要改系统默认 Python），然后重跑。"; exit 2 }

$Up = Join-Path $Root "third_party\LIVoice-Simul"
$TorchIdx = "https://download.pytorch.org/whl/cpu"
# 上游 requirements 去掉 CUDA 专用的 fla-core
$UpReq = Join-Path $Root "results\_upstream_req_nofla.txt"
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false
$reqLines = [System.IO.File]::ReadAllLines((Join-Path $Up "requirements.txt"), [System.Text.Encoding]::UTF8) | Where-Object { $_ -notmatch "^\s*fla-core" }
[System.IO.File]::WriteAllLines($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($UpReq), [string[]]$reqLines, $Utf8NoBom)  # LIV-002a: PS5.1 GBK/BOM fix

function New-Venv($name) {
    if (-not (Test-Path $name)) { & $py[0] $py[1] -m venv $name }
    $exe = Join-Path $Root "$name\Scripts\python.exe"
    & $exe -m pip install -q @PipArgs --upgrade pip; if ($LASTEXITCODE -ne 0) { throw "pip install failed rc=$LASTEXITCODE" }
    return $exe
}

if ($Only -ne "rt") {
    Write-Host "== .venv_export（导出/量化/CPU 参考）"
    $e = New-Venv ".venv_export"
    & $e -m pip install -q torch==2.9.1 torchaudio==2.9.1 --index-url $TorchIdx @(if ($Proxy) { @("--proxy", $Proxy) }); if ($LASTEXITCODE -ne 0) { throw "pip install failed rc=$LASTEXITCODE" }
    & $e -m pip install -q @PipArgs -r $UpReq; if ($LASTEXITCODE -ne 0) { throw "pip install failed rc=$LASTEXITCODE" }
    & $e -m pip install -q @PipArgs openvino==2026.5.0 nncf pytest; if ($LASTEXITCODE -ne 0) { throw "pip install failed rc=$LASTEXITCODE" }
    & $e -m pip freeze | Set-Content results\liv001_pip_export.txt -Encoding utf8
    & $e -c "import torch,transformers,openvino,nncf;print('export OK torch',torch.__version__,'tf',transformers.__version__,'ov',openvino.__version__,'nncf',nncf.__version__)"
}
if ($Only -ne "export") {
    Write-Host "== .venv_rt（运行时：OV + CPU torch 作胶水）"
    $r = New-Venv ".venv_rt"
    & $r -m pip install -q torch==2.9.1 torchaudio==2.9.1 --index-url $TorchIdx @(if ($Proxy) { @("--proxy", $Proxy) }); if ($LASTEXITCODE -ne 0) { throw "pip install failed rc=$LASTEXITCODE" }
    & $r -m pip install -q @PipArgs -r $UpReq; if ($LASTEXITCODE -ne 0) { throw "pip install failed rc=$LASTEXITCODE" }
    & $r -m pip install -q @PipArgs openvino==2026.5.0 openvino-tokenizers==2026.5.0.0 openvino-genai==2026.5.0.0 aiohttp==3.14.3 psutil pytest; if ($LASTEXITCODE -ne 0) { throw "pip install failed rc=$LASTEXITCODE" }
    & $r -m pip freeze | Set-Content results\liv001_pip_rt.txt -Encoding utf8
    & $r -c "import openvino as ov;c=ov.Core();print('rt OK ov',ov.__version__,'devices',c.available_devices);[print(' ',d,c.get_property(d,'FULL_DEVICE_NAME')) for d in c.available_devices]"
}
