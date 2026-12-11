param([Parameter(Mandatory)][string]$RunDirectory)
$ErrorActionPreference = 'Stop'
$Blender = 'C:/Program Files/Blender Foundation/Blender 4.5/blender.exe'
$cache = Join-Path (Resolve-Path -LiteralPath $RunDirectory) 'cache'
$env:BLENDER_USER_CONFIG = Join-Path $cache 'blender_config'
$env:BLENDER_USER_SCRIPTS = Join-Path $cache 'blender_scripts'
$env:TEMP = $cache
$env:TMP = $cache
foreach ($g in 'dense_42','dense_43','sparse_42','sparse_43') {
    $sentinel = "$RunDirectory/conditioned_sliding/$g/run_timing.json"
    while (-not (Test-Path -LiteralPath $sentinel)) {
        Start-Sleep -Seconds 8
    }
    $jobs = @("hard_cut/$g","overlap_blend/$g","conditioned_sliding/$g")
    & $Blender -b -t 2 --factory-startup --python-exit-code 2 --python "$RunDirectory/scripts/export.py" -- @jobs 2>&1 |
        Tee-Object "$RunDirectory/logs/export_$g.log"
    if ($LASTEXITCODE) {exit $LASTEXITCODE}
}
