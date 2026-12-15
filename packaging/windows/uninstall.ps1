# Tomo: uninstall the Tomo that the one-line install (install.ps1) put in
# %LOCALAPPDATA%\Programs\Tomo: Start menu -> Tomo -> Uninstall Tomo, or
# Settings -> Apps -> Tomo -> Uninstall. (A Tomo from the .exe installer has
# the .exe's own uninstaller.)
#
# Takes away Tomo's code, its Python (.venv), the Start menu shortcuts and the
# entry in Settings -> Apps. Keeps, as the .exe's uninstaller does, your
# settings (.env, in that folder), and what Tomo remembers with its voice and
# camera models (%APPDATA%\tomo); and Ollama with its models, a program of its
# own (Settings -> Apps -> Ollama).

# Not "Stop": everything that can be taken away is, and what can't is told.
$ErrorActionPreference = "Continue"
$app = Join-Path $env:LOCALAPPDATA "Programs\Tomo"
$menu = Join-Path ([Environment]::GetFolderPath("Programs")) "Tomo"
$entry = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Tomo"

function Stop-Tomo {
    # Tomo, and the helpers it started (the voices, "Hey Tomo", the camera),
    # hold files in the folder that goes.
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

Set-Location $env:TEMP  # not inside the folder that goes
Write-Host "Uninstalling Tomo from $app..." -ForegroundColor Cyan
Stop-Tomo
Remove-Item $menu -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item $entry -Recurse -Force -ErrorAction SilentlyContinue
$left = @()
foreach ($item in @(Get-ChildItem -LiteralPath $app -Force -ErrorAction SilentlyContinue)) {
    if ($item.Name -eq ".env") { continue }  # the settings stay
    Remove-Item -LiteralPath $item.FullName -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $item.FullName) { $left += $item.FullName }
}
if ($left.Count -gt 0) {
    Write-Host "Some of Tomo's files are in use and stayed:" -ForegroundColor Yellow
    $left | ForEach-Object { Write-Host "  $_" }
    Write-Host "Close Tomo (and restart the computer if that doesn't help), then uninstall it again."
    if (-not $env:CI) { Start-Sleep -Seconds 15 }
    exit 1
}
Write-Host "Tomo is uninstalled." -ForegroundColor Green
Write-Host "Kept: your settings ($app\.env), and what Tomo remembers with its voice and camera models ($env:APPDATA\tomo)."
Write-Host "Delete those folders to remove them too. Ollama and its models stay as well: Settings -> Apps -> Ollama."
if (-not $env:CI) { Start-Sleep -Seconds 8 }
exit 0
