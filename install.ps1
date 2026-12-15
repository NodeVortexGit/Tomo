# Tomo: install it with one line in PowerShell, without the installer (.exe):
#
#   irm https://raw.githubusercontent.com/NodeVortexGit/Tomo/main/install.ps1 | iex
#
# It does what Tomo-Setup-<version>.exe does, with no downloaded program for
# SmartScreen to stop:
#   1. Tomo's code, from GitHub, into %LOCALAPPDATA%\Programs\Tomo, for this
#      user only (no admin rights needed), laid out as the installer does;
#   2. packaging/windows/setup.ps1: the Microsoft Visual C++ runtime, if it's
#      missing (then Windows asks for permission once), and Tomo's Python and
#      packages (with uv);
#   3. the voice, "Hey Tomo" and camera models (about 2 GB);
#   4. packaging/windows/get-model.ps1: Ollama and Tomo's three models
#      (about 12 GB);
#   5. Start menu shortcuts, and Tomo in Settings -> Apps, to uninstall it
#      (packaging/windows/uninstall.ps1);
#   6. and starts Tomo.
# Everything is downloaded once, so the first time takes a while. Run the same
# line again to update Tomo: your settings (.env) stay, and so does what Tomo
# remembers (that's in %APPDATA%\tomo). A Tomo installed with the .exe is
# updated the same way, and keeps the .exe's shortcuts and uninstaller.
#
# Options, set before the line above (e.g. $env:TOMO_SKIP_OLLAMA = "1"):
#   TOMO_SKIP_MODELS=1   without the voice, "Hey Tomo" and camera models
#   TOMO_SKIP_OLLAMA=1   without Ollama and its models (e.g. with LM Studio)
#   TOMO_MODEL=...       another model in Ollama for Tomo to think with
#   TOMO_REF=...         a branch, tag or commit of Tomo (default: main)
#
# Windows PowerShell 5.1 or PowerShell 7. It all runs in one block, so its
# variables and functions don't stay behind in your PowerShell.

& {
    if ($env:OS -ne "Windows_NT") {
        Write-Host "This installs Tomo on Windows. On Linux: install.sh, in Tomo's folder." -ForegroundColor Yellow
        return
    }
    if (-not [Environment]::Is64BitOperatingSystem) {
        Write-Host "Tomo needs 64-bit Windows." -ForegroundColor Yellow
        return
    }
    # Not "Stop": Windows PowerShell 5.1 can take what a program writes to its
    # error stream (uv and Python write their progress there) for a failure.
    # What must work says so itself (-ErrorAction Stop, throw).
    $ErrorActionPreference = "Continue"
    $ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is many times faster without its progress bar
    # GitHub needs TLS 1.2, which older Windows PowerShell doesn't offer unasked.
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $repo = "NodeVortexGit/Tomo"
    $ref = if ($env:TOMO_REF) { $env:TOMO_REF } else { "main" }
    $entry = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Tomo"
    # Where Tomo-Setup.exe lists itself. A Tomo it installed is updated in its
    # own folder (which can be another), and keeps its shortcuts and uninstaller.
    $setupEntry = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{B17E68AD-81CF-48DC-B460-84DCF1752092}_is1"
    $fromSetup = Test-Path $setupEntry
    $app = Join-Path $env:LOCALAPPDATA "Programs\Tomo"
    if ($fromSetup) {
        $installed = (Get-ItemProperty $setupEntry -ErrorAction SilentlyContinue).InstallLocation
        if ($installed) { $app = $installed.TrimEnd("\") }
    }
    $tools = Join-Path $app "tools"
    $python = Join-Path $app ".venv\Scripts\python.exe"
    $pythonw = Join-Path $app ".venv\Scripts\pythonw.exe"
    $menu = Join-Path ([Environment]::GetFolderPath("Programs")) "Tomo"
    $windowsPowerShell = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    # The installer's own scripts do the work, in Windows PowerShell, as when the installer runs them.
    $scriptArgs = @("-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File")

    function Test-Option([string]$value) {
        return [bool]$value -and $value -notin @("0", "false", "no")
    }

    function Get-File([string]$url, [string]$path) {
        for ($attempt = 1; $true; $attempt++) {
            try {
                Invoke-WebRequest -Uri $url -OutFile $path -UseBasicParsing -ErrorAction Stop
                return
            }
            catch {
                if ($attempt -ge 3) { throw "couldn't download $url ($_)" }
                Start-Sleep -Seconds (5 * $attempt)
            }
        }
    }

    function Stop-Tomo {
        # Tomo, and the helpers it started (the voices, "Hey Tomo", the camera),
        # hold files that are about to change.
        $found = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -and ($_.CommandLine -match '\s-m\s+tomo\b' -or
                $_.CommandLine.IndexOf($app, [StringComparison]::OrdinalIgnoreCase) -ge 0) })
        if ($found.Count -eq 0) { return }
        Write-Host "Closing Tomo first..."
        foreach ($p in $found) {
            $process = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
            if ($process) { [void]$process.CloseMainWindow() }
        }
        Start-Sleep -Seconds 5
        foreach ($p in $found) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 1
    }

    function New-Shortcut([string]$name, [string]$target, [string]$arguments) {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $menu "$name.lnk"))
        $link.TargetPath = $target
        $link.Arguments = $arguments
        $link.WorkingDirectory = $app
        $link.Save()
    }

    try {
        if (Test-Path (Join-Path $app "tomo\__main__.py")) {
            Write-Host "Updating Tomo in $app" -ForegroundColor Cyan
        }
        else {
            Write-Host "Installing Tomo in $app, for this user (no admin rights needed)" -ForegroundColor Cyan
        }
        Write-Host "Everything runs on this computer. This downloads what Tomo needs once, so the first time takes a while."
        Stop-Tomo

        # 1. Tomo's code, laid out as the installer lays it out (packaging/windows/tomo.iss).
        $temp = Join-Path ([IO.Path]::GetTempPath()) ("tomo-install-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
        New-Item -ItemType Directory -Path $temp -ErrorAction Stop | Out-Null
        try {
            Write-Host "Downloading Tomo ($ref)..."
            Get-File "https://github.com/$repo/archive/$ref.zip" (Join-Path $temp "tomo.zip")
            Expand-Archive -Path (Join-Path $temp "tomo.zip") -DestinationPath (Join-Path $temp "code") -Force -ErrorAction Stop
            $source = @(Get-ChildItem (Join-Path $temp "code") -Directory)[0].FullName
            Write-Host "Downloading uv, which sets up Tomo's Python..."
            Get-File "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" (Join-Path $temp "uv.zip")
            Expand-Archive -Path (Join-Path $temp "uv.zip") -DestinationPath (Join-Path $temp "uv") -Force -ErrorAction Stop

            # The old code goes first, so nothing taken out of Tomo stays behind
            # (its Python, the settings and the characters stay).
            foreach ($folder in "tomo", "scripts") {
                Remove-Item (Join-Path $app $folder) -Recurse -Force -ErrorAction SilentlyContinue
            }
            $files = @(
                @("tomo\*.py", "tomo"), @("tomo\*.html", "tomo"), @("tomo\body\*.py", "tomo\body"), @("tomo\body\*.glsl", "tomo\body"),
                @("scripts\*.py", "scripts"), @("assets\characters\*.vrm", "assets\characters"),
                @("assets\grammar\*.json", "assets\grammar"),
                @("pyproject.toml", ""), @("README.md", ""), @("LICENSE", ""),
                @("packaging\windows\setup.ps1", "tools"), @("packaging\windows\get-model.ps1", "tools")
            )
            if (-not $fromSetup) { $files += , @("packaging\windows\uninstall.ps1", "tools") }
            foreach ($pair in $files) {
                $to = if ($pair[1]) { Join-Path $app $pair[1] } else { $app }
                New-Item -ItemType Directory -Force -Path $to -ErrorAction Stop | Out-Null
                Copy-Item -Path (Join-Path $source $pair[0]) -Destination $to -Force -ErrorAction Stop
            }
            $settings = Join-Path $app ".env"
            if (-not (Test-Path $settings)) { Copy-Item (Join-Path $source ".env.example") $settings -ErrorAction Stop }
            Copy-Item (Join-Path $temp "uv\uv.exe") $tools -Force -ErrorAction Stop
        }
        finally {
            Remove-Item $temp -Recurse -Force -ErrorAction SilentlyContinue
        }

        Push-Location $app
        try {
            # 2. Tomo's Python and packages, and the Visual C++ runtime they need.
            & $windowsPowerShell @scriptArgs (Join-Path $tools "setup.ps1")
            if ($LASTEXITCODE -ne 0) { throw "Tomo's Python didn't set up (why: above)" }
            # 3. The voices, "Hey Tomo" and the camera.
            if (-not (Test-Option $env:TOMO_SKIP_MODELS)) {
                & $python -u (Join-Path $app "scripts\setup_models.py")
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "Some of the voice and camera models didn't download. Start menu -> Tomo -> Set up Tomo's voice and camera finishes them." -ForegroundColor Yellow
                }
            }
            # 4. Ollama, its settings for Gemma 4, and Tomo's three models.
            if (-not (Test-Option $env:TOMO_SKIP_OLLAMA)) {
                $models = @()
                if ($env:TOMO_MODEL) { $models = @("-Model", $env:TOMO_MODEL) }
                & $windowsPowerShell @scriptArgs (Join-Path $tools "get-model.ps1") @models
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "Ollama or Tomo's models didn't finish. Start menu -> Tomo -> Download Tomo's models finishes them." -ForegroundColor Yellow
                }
            }
        }
        finally {
            Pop-Location
            # Programs started from here worked in Tomo's folder; this PowerShell shouldn't keep holding it.
            [Environment]::CurrentDirectory = (Get-Location -PSProvider FileSystem).ProviderPath
        }

        # 5. The Start menu, and Settings -> Apps (a Tomo from the .exe has its own,
        # and then this one's entry, from an earlier one-line install, goes).
        if ($fromSetup) {
            Remove-Item $entry -Force -ErrorAction SilentlyContinue
        }
        else {
            New-Item -ItemType Directory -Force -Path $menu -ErrorAction Stop | Out-Null
            $run = "-NoProfile -ExecutionPolicy Bypass -File "
            New-Shortcut "Tomo" $pythonw "-m tomo"
            New-Shortcut "Set up Tomo's voice and camera" $windowsPowerShell ($run + "`"$tools\setup.ps1`" -Models")
            New-Shortcut "Download Tomo's models" $windowsPowerShell ($run + "`"$tools\get-model.ps1`"")
            New-Shortcut "Tomo settings" (Join-Path $env:SystemRoot "System32\notepad.exe") "`"$app\.env`""
            New-Shortcut "Uninstall Tomo" $windowsPowerShell ($run + "`"$tools\uninstall.ps1`"")

            $version = (Select-String -Path (Join-Path $app "pyproject.toml") -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
            New-Item -Path $entry -Force -ErrorAction Stop | Out-Null
            $values = [ordered]@{
                DisplayName     = "Tomo"
                DisplayVersion  = $version
                Publisher       = "NodeVortex"
                DisplayIcon     = $pythonw
                InstallLocation = $app
                URLInfoAbout    = "https://github.com/$repo"
                UninstallString = "`"$windowsPowerShell`" -NoProfile -ExecutionPolicy Bypass -File `"$tools\uninstall.ps1`""
            }
            foreach ($name in $values.Keys) {
                New-ItemProperty -Path $entry -Name $name -Value $values[$name] -PropertyType String -Force -ErrorAction Stop | Out-Null
            }
            foreach ($name in "NoModify", "NoRepair") {
                New-ItemProperty -Path $entry -Name $name -Value 1 -PropertyType DWord -Force -ErrorAction Stop | Out-Null
            }
        }

        # 6. Tomo.
        Write-Host "Tomo is ready." -ForegroundColor Green
        if (-not $env:CI) {
            Start-Process -FilePath $pythonw -ArgumentList "-m", "tomo" -WorkingDirectory $app
            Write-Host "Tomo is starting: click the character to chat. Next time: Start menu -> Tomo."
        }
    }
    catch {
        Write-Host "Tomo didn't install: $_" -ForegroundColor Yellow
        Write-Host "Run the same line again to try again; what's already done is kept."
    }
}
