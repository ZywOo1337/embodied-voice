param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PrototypeArgs)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$prototypeBundled = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
if (Test-Path -LiteralPath $prototypeBundled) {
    $prototypePython = $prototypeBundled
} else {
    $prototypePython = (Get-Command python -ErrorAction Stop).Source
}
if (-not $PrototypeArgs -or $PrototypeArgs.Count -eq 0) { $PrototypeArgs = @('demo') }
& $prototypePython (Join-Path $PSScriptRoot 'run.py') @PrototypeArgs
exit $LASTEXITCODE
