# Tomo: set up Tomo's Python, and (with -Models) the voice, "Hey Tomo" and
# the health programme's camera.
#
# Makes sure Windows has the Microsoft Visual C++ runtime that Tomo's
# packages are built against (the memory, the chat window, the voices and
# speech recognition all need it, and none brings its own), makes Tomo's own
# Python environment (.venv in Tomo's folder, with uv), installs what Tomo
# needs into it, and with -Models downloads the speech models (Piper's
# voices, BgTTS, Vosk and Parakeet) and the pose model. Everything runs on
# this computer; this only needs the internet once. Run it again any time to
# repair or finish the setup.

param([switch]$Models)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is many times faster without its progress bar
$tools = $PSScriptRoot
$app = Split-Path -Parent $tools
$venv = Join-Path $app ".venv"
$python = Join-Path $venv "Scripts\python.exe"
$uv = Join-Path $tools "uv.exe"
# Microsoft's links to the latest Visual C++ 2015-2022 (v14) runtime, x64.
$RuntimeUrls = "https://aka.ms/vc14/vc_redist.x64.exe", "https://aka.ms/vs/17/release/vc_redist.x64.exe"
# Packages built with Visual Studio 2022 17.10 or newer crash with an older runtime.
$MinimumRuntime = [version]"14.40"

function Get-RuntimeVersion {
    # The 64-bit one, even from a 32-bit PowerShell.
    $folder = if ([Environment]::Is64BitProcess) { "System32" } else { "Sysnative" }
    $dll = Join-Path $env:SystemRoot "$folder\msvcp140.dll"
    if (-not (Test-Path $dll)) { return $null }
    $info = (Get-Item $dll).VersionInfo
    return [version]"$($info.FileMajorPart).$($info.FileMinorPart).$($info.FileBuildPart)"
}

function Install-Runtime {
    $version = Get-RuntimeVersion
    if ($version -and $version -ge $MinimumRuntime) {
        Write-Host "The Microsoft Visual C++ runtime is there ($version)."
        return
    }
    Write-Host "Installing the Microsoft Visual C++ runtime, which Tomo's packages need (Windows asks for permission once)..." -ForegroundColor Cyan
    $setup = Join-Path $env:TEMP "vc_redist.x64.exe"
    $downloaded = $false
    foreach ($url in $RuntimeUrls) {
        try {
            Invoke-WebRequest -Uri $url -OutFile $setup -UseBasicParsing
            $downloaded = $true
            break
        }
        catch { Write-Host "  couldn't download it from $url ($_)" }
    }
    if (-not $downloaded) { throw "the runtime didn't download" }
    # Waits for it alone (it may start helpers of its own that stay).
    $run = Start-Process -FilePath $setup -ArgumentList "/install", "/passive", "/norestart" -Verb RunAs -PassThru
    $run.WaitForExit()
    Remove-Item $setup -ErrorAction SilentlyContinue
    # 0: installed; 1638: a newer one was there already; 3010: installed, Windows restarts it later.
    if ($run.ExitCode -notin 0, 1638, 3010) { throw "its installer stopped with code $($run.ExitCode)" }
    Write-Host "The Microsoft Visual C++ runtime is installed ($(Get-RuntimeVersion))." -ForegroundColor Green
}

Write-Host "Setting up Tomo. Everything runs on this computer; this downloads what it needs once." -ForegroundColor Cyan
try {
    try {
        Install-Runtime
    }
    catch {
        # Not the end: many computers have a runtime that works already.
        Write-Host "The Microsoft Visual C++ runtime didn't install: $_" -ForegroundColor Yellow
        Write-Host "If Tomo doesn't start, install it from https://aka.ms/vc14/vc_redist.x64.exe" -ForegroundColor Yellow
    }
    if (-not (Test-Path $python)) {
        & $uv venv --python 3.12 $venv
        if ($LASTEXITCODE -ne 0) { throw "couldn't create the Python environment" }
    }
    & $uv pip install --python $python --no-sources --torch-backend cpu -r (Join-Path $app "pyproject.toml") --extra all
    if ($LASTEXITCODE -ne 0) { throw "couldn't install Tomo's Python packages" }
    if ($Models) {
        & $python (Join-Path $app "scripts\setup_models.py")
        if ($LASTEXITCODE -ne 0) { throw "some models didn't download" }
        Write-Host "Tomo's voice and camera are ready." -ForegroundColor Green
    }
    Write-Host "Tomo is set up." -ForegroundColor Green
    Start-Sleep -Seconds 3
}
catch {
    Write-Host "The setup didn't finish: $_" -ForegroundColor Yellow
    Write-Host "To try again: Start menu -> Tomo -> Set up Tomo's voice and camera."
    # Keeps the window open to read this, when someone can press Enter (not with -NonInteractive, as install.ps1 runs it).
    if ([Environment]::UserInteractive -and -not ([Environment]::GetCommandLineArgs() -match '^[-/]noni')) { Read-Host "Press Enter to close" }
    exit 1
}
