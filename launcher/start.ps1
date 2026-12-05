# HexEdge launcher, started by "HexEdge-Coach.bat":
#   1. update: fetch the newest version from GitHub and switch to it, model weights included (Git LFS); installs
#      Git first if it's missing
#   2. install: Python 3.12 if it's missing, then the packages: recorder\.venv (recorder + coach, with the CUDA
#      build of torch) and recorder\.venv-paddle (text reading); again only when the package lists change
#   3. start: the recorder in the background (it reads your game while you play; F9 starts and stops a
#      recording), then the coach, and open the coach in the browser
# Your settings (coach\config.toml, recorder\config.toml) and games (recorder\data\sessions) are never touched
# by an update. Keep this file plain ASCII: Windows PowerShell 5.1 reads scripts without a BOM as ANSI.

param([switch]$Relaunched)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

$Repo      = 'https://github.com/Oqvista/HexEdge.git'
$Branch    = 'main'
$Root      = Split-Path -Parent $PSScriptRoot
$Coach     = Join-Path $Root 'coach'
$Recorder  = Join-Path $Root 'recorder'
$Venv      = Join-Path $Recorder '.venv'
$VenvPy    = Join-Path $Venv 'Scripts\python.exe'
$Paddle    = Join-Path $Recorder '.venv-paddle'
$PaddlePy  = Join-Path $Paddle 'Scripts\python.exe'
$CoachUrl  = 'http://127.0.0.1:8766/'
$RecUrl    = 'http://127.0.0.1:8765/'
$MinDriver = 580          # CUDA 13 needs an NVIDIA driver of the 580 series or newer

try { $Host.UI.RawUI.WindowTitle = 'HexEdge Coach' } catch { }

function Say([string]$msg) { Write-Host "  $msg" }
function Warn([string]$msg) { Write-Host "  $msg" -ForegroundColor Yellow }
function Step([string]$msg) { Write-Host ''; Write-Host "> $msg" -ForegroundColor Cyan }
function Fail([string]$msg) {
    Write-Host ''
    Write-Host "  $msg" -ForegroundColor Red
    Write-Host ''
    Read-Host '  Press Enter to close' | Out-Null
    exit 1
}
function Update-PathFromRegistry {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                [Environment]::GetEnvironmentVariable('Path', 'User')
}
function Install-WithWinget([string]$id, [string]$name, [string[]]$extra) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { return }
    Say "Installing $name. This happens once; Windows may ask for permission: click Yes."
    $wargs = @('install', '--id', $id, '-e', '--silent', '--accept-package-agreements',
               '--accept-source-agreements') + $extra
    & winget @wargs | Out-Host
    Update-PathFromRegistry
}

# ------------------------------------------------------------------ 1. update

function Find-Git {
    $g = Get-Command git -ErrorAction SilentlyContinue
    if ($g) { return $g.Source }
    foreach ($p in @("$env:ProgramFiles\Git\cmd\git.exe", "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

$script:LauncherChanged = $false

function Update-App {
    Step 'Checking for a newer version'
    $git = Find-Git
    if (-not $git) {
        Install-WithWinget 'Git.Git' 'Git (used to download the app and its updates)' @()
        $git = Find-Git
    }
    if (-not $git) {
        Warn 'Git is not installed, so this start skips the update check.'
        Warn 'Install it from https://git-scm.com/download/win and start again.'
        return
    }
    & $git lfs version *> $null
    if ($LASTEXITCODE -ne 0) {
        Fail ('Git LFS is missing (it downloads the model weights). Install Git from ' +
              'https://git-scm.com/download/win (it includes LFS) and start again.')
    }
    if (-not (Test-Path (Join-Path $Root '.git'))) {
        # downloaded as a ZIP: turn the folder into a copy that can update itself
        Say 'First start: linking this folder to the online version.'
        & $git -C $Root init -q | Out-Host
        & $git -C $Root remote add origin $Repo | Out-Host
    }
    & $git -C $Root lfs install --local | Out-Null
    $before = (& $git -C $Root rev-parse -q --verify HEAD) | Select-Object -First 1
    & $git -C $Root fetch -q origin $Branch | Out-Host
    if ($LASTEXITCODE -ne 0) {
        Warn 'GitHub could not be reached: starting the version you have.'
        return
    }
    $latest = (& $git -C $Root rev-parse "origin/$Branch") | Select-Object -First 1
    if ($before -and $before -eq $latest) {
        Say 'You have the newest version.'
        & $git -C $Root lfs pull | Out-Host               # weights an interrupted first start didn't finish
        return
    }
    Say 'Downloading the newest version (the model weights make the first download a few hundred MB) ...'
    # the app's own files are replaced by the new version; settings and games are not part of it, so they stay
    & $git -C $Root checkout -q -f -B $Branch "origin/$Branch" | Out-Host
    if ($LASTEXITCODE -ne 0) { Fail 'The update could not be applied. Close other windows of the app and try again.' }
    & $git -C $Root branch -q --set-upstream-to "origin/$Branch" $Branch | Out-Host
    & $git -C $Root lfs pull | Out-Host
    if ($LASTEXITCODE -ne 0) { Fail 'The model weights could not be downloaded. Check your internet connection and start again.' }
    Say ("Updated to the newest version (" + $latest.Substring(0, 7) + ").")
    if (-not $before) { $script:LauncherChanged = $true; return }
    $changed = & $git -C $Root diff --name-only $before $latest -- launcher
    if ($changed) { $script:LauncherChanged = $true }
}

# ------------------------------------------------------------------ 2. install

function Test-Nvidia {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) {
        Warn 'No NVIDIA graphics driver found. Reading your game needs an NVIDIA card (RTX); the coach still starts.'
        return
    }
    $line = (& $smi.Source --query-gpu=name,driver_version --format=csv,noheader) | Select-Object -First 1
    if (-not $line) { return }
    $name, $ver = $line.Split(',') | ForEach-Object { $_.Trim() }
    $major = 0
    [void][int]::TryParse(($ver -split '\.')[0], [ref]$major)
    if ($major -lt $MinDriver) {
        Warn "Your NVIDIA driver ($ver) is too old for reading the game: update it (GeForce Experience / NVIDIA app,"
        Warn "or nvidia.com/drivers) to version $MinDriver or newer, then start again. The coach still starts."
    } else {
        Say "Graphics card: $name, driver $ver."
    }
}

function Test-Python312([string]$exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return $false }
    $v = (& $exe -c "import sys; print('%d.%d' % sys.version_info[:2])") | Select-Object -First 1
    return $v -eq '3.12'
}

function Find-Python {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        $exe = (& $py.Source -3.12 -c "import sys; print(sys.executable)" 2>$null) | Select-Object -First 1
        if (Test-Python312 $exe) { return $exe }
    }
    foreach ($p in @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
                     "$env:ProgramFiles\Python312\python.exe")) {
        if (Test-Python312 $p) { return $p }
    }
    return $null
}

function Get-ListHash([string]$file) {
    # fingerprint of a package list, the same whatever line endings Git gave the file
    $text = [IO.File]::ReadAllText($file) -replace "`r`n", "`n"
    $sha = [Security.Cryptography.SHA256]::Create()
    return [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text))) -replace '-', ''
}

function Install-Env([string]$venv, [string]$venvPy, [string]$requirements, [string]$what) {
    if (-not ((Test-Path $venvPy) -and (Test-Python312 $venvPy))) {
        $python = Find-Python
        if (-not $python) {
            Install-WithWinget 'Python.Python.3.12' 'Python 3.12' @('--scope', 'user')
            $python = Find-Python
        }
        if (-not $python) {
            Start-Process 'https://www.python.org/downloads/release/python-3120/'
            Fail ('Python 3.12 is needed and could not be installed automatically. Install "Python 3.12" from ' +
                  'the page that just opened, then start again.')
        }
        if (Test-Path $venv) { Remove-Item -Recurse -Force $venv }
        & $python -m venv $venv | Out-Host
        if (-not (Test-Path $venvPy)) { Fail "Setting up Python for the $what failed (see the lines above)." }
    }
    $stamp = Join-Path $venv 'hexedge-requirements.sha256'
    $hash = Get-ListHash $requirements
    $have = if (Test-Path $stamp) { (Get-Content $stamp -Raw).Trim() } else { '' }
    if ($have -ne $hash) {
        Step "Installing the $what's packages (the first time several GB: this takes a while)"
        & $venvPy -m pip install --disable-pip-version-check --upgrade pip | Out-Null
        & $venvPy -m pip install --disable-pip-version-check -r $requirements | Out-Host
        if ($LASTEXITCODE -ne 0) { Fail 'Installing failed. Check your internet connection and start again.' }
        Set-Content -Path $stamp -Value $hash -Encoding ascii
    }
}

function Install-App {
    Step 'Checking what the app needs'
    Test-Nvidia
    Install-Env $Venv $VenvPy (Join-Path $Recorder 'requirements.txt') 'app'
    Install-Env $Paddle $PaddlePy (Join-Path $Recorder 'requirements-ocr.txt') 'text reader'
    Say 'Everything is installed.'
}

# ------------------------------------------------------------------ 3. start

function Test-Up([string]$url) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 $url
        return $r.StatusCode -eq 200
    } catch {
        return $false
    }
}

function Start-InThisWindow([string]$dir, [string]$module, [string]$log) {
    $logDir = Split-Path -Parent $log
    if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force $logDir | Out-Null }
    $p = Start-Process -FilePath $VenvPy -ArgumentList @('-m', $module) -WorkingDirectory $dir -NoNewWindow `
                       -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $null = $p.Handle      # keeps the exit code readable after it stops (a Windows PowerShell quirk)
    return $p
}

function Wait-Up([string]$url, $proc, [int]$seconds) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline -and -not $proc.HasExited) {
        if (Test-Up $url) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Start-App {
    if (Test-Up "$($CoachUrl)api/health") {
        Say 'The app is already running: opening the coach.'
        Start-Process $CoachUrl
        Start-Sleep -Seconds 2
        return
    }
    $env:TORCH_HOME = Join-Path $Recorder 'data\torch'     # DINOv2 comes with the app: nothing from torch.hub online
    $logs = Join-Path $Recorder 'data\logs'

    Step 'Starting'
    $rec = $null
    if (Test-Up "$($RecUrl)api/status") {
        Say 'The recorder is already running.'
    } else {
        $rec = Start-InThisWindow $Recorder 'hexedge_recorder' (Join-Path $logs 'recorder-console.log')
        if (-not (Wait-Up "$($RecUrl)api/status" $rec 120)) {
            Warn 'The recorder did not start, so the coach can not read your game. Its log:'
            Warn "  $logs\recorder-console.log.err"
        }
    }
    $coach = Start-InThisWindow $Coach 'hexedge_coach' (Join-Path $logs 'coach-console.log')
    if (Wait-Up "$($CoachUrl)api/health" $coach 90) {
        Start-Process $CoachUrl
    }
    Write-Host ''
    Say "The coach is open in your browser ($CoachUrl)."
    Say 'In a game: press F9 to start recording, F9 again to stop (it also stops when the game closes).'
    Say 'Keep this window open while you play. Closing it stops the app.'
    $coach.WaitForExit()
    if ($rec -and -not $rec.HasExited) { Stop-Process -Id $rec.Id -Force }
    if ($coach.ExitCode -and $coach.ExitCode -ne 0) {
        Fail "The coach stopped with an error (code $($coach.ExitCode)). Its log: $logs\coach-console.log.err"
    }
}

# ------------------------------------------------------------------ main

Write-Host ''
Write-Host '  HexEdge Coach' -ForegroundColor Yellow
if (-not $Relaunched) {
    Update-App
    if ($script:LauncherChanged) {
        # this launcher was updated too: run the new one (it skips the update check)
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath -Relaunched
        exit $LASTEXITCODE
    }
}
Install-App
Start-App
