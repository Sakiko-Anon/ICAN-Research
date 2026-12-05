$ErrorActionPreference='Stop'
$dir=$PSScriptRoot
$exe="$HOME\.kimi-code\bin\kimi.exe"
$task=[IO.File]::ReadAllText("$dir\TASK_KIMI.md")
Set-Location -LiteralPath 'D:\Projects\SSH\ican'
try {
  & $exe --output-format stream-json -p $task *> "$dir\logs\kimi_cli.log"
  $status=$LASTEXITCODE
} catch {
  $_ | Out-File -LiteralPath "$dir\logs\launcher_error.log" -Encoding utf8
  $status=1
} finally {
  [IO.File]::WriteAllText("$dir\logs\kimi_exit.txt",[string]$status)
}
exit $status