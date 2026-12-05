# HexEdge diagnostics, started by "HexEdge-Diagnostics.bat": packs what's needed to see why something doesn't
# work into one zip on the desktop, to send to whoever helps you. It contains the app's logs, its settings, the
# graphics card and monitor, and for the last 3 games what the app read (no video, no screenshots). The logs
# and read results include the player names of your lobbies.
# Keep this file plain ASCII: Windows PowerShell 5.1 reads scripts without a BOM as ANSI.

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

$Root     = Split-Path -Parent $PSScriptRoot
$Recorder = Join-Path $Root 'recorder'
$Coach    = Join-Path $Root 'coach'
$VenvPy   = Join-Path $Recorder '.venv\Scripts\python.exe'
$Stamp    = Get-Date -Format 'yyyyMMdd-HHmm'
$Work     = Join-Path $env:TEMP "HexEdge-diagnostics-$Stamp"
$Desktop  = [Environment]::GetFolderPath('Desktop')
$Zip      = Join-Path $Desktop "HexEdge-diagnostics-$Stamp.zip"

try { $Host.UI.RawUI.WindowTitle = 'HexEdge diagnostics' } catch { }
Write-Host ''
Write-Host '  HexEdge diagnostics' -ForegroundColor Yellow
Write-Host '  Collecting ...'

if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
New-Item -ItemType Directory -Force $Work | Out-Null

function Copy-IfThere([string]$src, [string]$dstDir) {
    if (Test-Path $src) {
        New-Item -ItemType Directory -Force $dstDir | Out-Null
        Copy-Item -Recurse -Force $src $dstDir
    }
}

# the machine: app version, Windows, graphics card, monitors, Python environments
$sys = Join-Path $Work 'system.txt'
& {
    '== app version'
    $git = Get-Command git -ErrorAction SilentlyContinue
    if ($git) { & $git.Source -C $Root log -1 --format='%h %ci %s' }
    '== windows'
    [Environment]::OSVersion.VersionString
    '== graphics card'
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) { & $smi.Source --query-gpu=name,driver_version,memory.total --format=csv } else { 'nvidia-smi not found' }
    Get-CimInstance Win32_VideoController | ForEach-Object {
        "$($_.Name) | $($_.CurrentHorizontalResolution)x$($_.CurrentVerticalResolution) @ $($_.CurrentRefreshRate) Hz"
    }
    '== monitors as the recorder sees them'
    if (Test-Path $VenvPy) { Push-Location $Recorder; & $VenvPy -m hexedge_recorder monitors 2>&1; Pop-Location }
    '== display scaling (DPI) per monitor: 96 = 100 %, 144 = 150 %'
    Get-ItemProperty 'HKCU:\Control Panel\Desktop\WindowMetrics' -ErrorAction SilentlyContinue | Select-Object AppliedDPI
    '== python environments'
    foreach ($v in '.venv', '.venv-paddle') {
        $py = Join-Path $Recorder "$v\Scripts\python.exe"
        if (Test-Path $py) { "$v : " + (& $py --version 2>&1) } else { "$v : missing" }
    }
    if (Test-Path $VenvPy) {
        & $VenvPy -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1
    }
    '== text reader models'
    $px = Join-Path $env:USERPROFILE '.paddlex\official_models'
    if (Test-Path $px) { Get-ChildItem $px | ForEach-Object { $_.Name } } else { 'none downloaded yet' }
} *> $sys

# logs and settings
Copy-IfThere (Join-Path $Recorder 'data\logs') (Join-Path $Work 'recorder')
Copy-IfThere (Join-Path $Coach 'data\coach.log') (Join-Path $Work 'coach')
Copy-IfThere (Join-Path $Recorder 'config.toml') (Join-Path $Work 'recorder')
Copy-IfThere (Join-Path $Coach 'config.toml') (Join-Path $Work 'coach')
Copy-IfThere (Join-Path $Recorder 'data\calibration\active.json') (Join-Path $Work 'recorder')

# the last 3 games: what was read, not the pictures
$sessions = Join-Path $Recorder 'data\sessions'
if (Test-Path $sessions) {
    Get-ChildItem $sessions -Directory | Sort-Object Name -Descending | Select-Object -First 3 | ForEach-Object {
        $dst = Join-Path $Work "games\$($_.Name)"
        foreach ($f in 'manifest.json', 'events.jsonl', 'perf_summary.json', 'frames.csv', 'ffmpeg.log',
                       'analysis\status.json', 'export\live.jsonl', 'views\hud.json', 'views\views.json',
                       'views\owner.json', 'views\units.json') {
            $src = Join-Path $_.FullName $f
            if (Test-Path $src) {
                $sub = Split-Path -Parent (Join-Path $dst $f)
                New-Item -ItemType Directory -Force $sub | Out-Null
                Copy-Item -Force $src $sub
            }
        }
    }
}

if (Test-Path $Zip) { Remove-Item -Force $Zip }
Compress-Archive -Path (Join-Path $Work '*') -DestinationPath $Zip -CompressionLevel Optimal
Remove-Item -Recurse -Force $Work

if (Test-Path $Zip) {
    $mb = [math]::Round((Get-Item $Zip).Length / 1MB, 1)
    Write-Host ''
    Write-Host "  Done: $Zip ($mb MB)" -ForegroundColor Green
    Write-Host '  Send this file to whoever helps you. It contains the player names of your last games.'
    Start-Process explorer.exe "/select,`"$Zip`""
} else {
    Write-Host '  The zip could not be made.' -ForegroundColor Red
}
Write-Host ''
Read-Host '  Press Enter to close' | Out-Null
