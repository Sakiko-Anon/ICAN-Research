param([string]$Distribution)
$ErrorActionPreference = 'Stop'
$wslArgs = @()
if ($Distribution) { $wslArgs += @('-d', $Distribution) }
$root = (& wsl.exe @wslArgs -- wslpath -a "$PSScriptRoot")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& wsl.exe @wslArgs --cd "$root" -- bash scripts/run_all.sh
exit $LASTEXITCODE
