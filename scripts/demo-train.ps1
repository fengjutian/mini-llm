# One-command TinyGpt demo: train -> eval -> sample.
#
#   pwsh scripts/demo-train.ps1                        # 1000 steps, TinyShakespeare
#   pwsh scripts/demo-train.ps1 -Steps 200 -Output target/demo.bin
#
param(
    [int]$Steps = 1000,
    [string]$Corpus = "datasets/tinyshakespeare.txt",
    [string]$Output = "checkpoints/demo.bin"
)

$ErrorActionPreference = "Stop"

$cliArgs = @(
    "run", "-q", "-p", "mini-llm-cli", "--",
    "train", "$Steps",
    "--hidden", "64", "--layers", "2", "--block", "48",
    "--seed", "7", "--early-stop", "0",
    "--output", $Output
)
if (Test-Path $Corpus) {
    $cliArgs += @("--corpus", $Corpus)
    Write-Host "corpus: $Corpus"
} else {
    Write-Host "corpus: datasets/tinyshakespeare.txt not found, using the built-in demo text"
}

Write-Host "== train =="
& cargo @cliArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== eval =="
$evalArgs = @("run", "-q", "-p", "mini-llm-cli", "--", "eval", "--checkpoint", $Output)
if (Test-Path $Corpus) { $evalArgs += @("--corpus", $Corpus) }
& cargo @evalArgs

Write-Host "== sample =="
& cargo run -q -p mini-llm-cli -- generate "ROMEO:" 30 0.7 `
    --repetition-penalty 1.3 --seed 1 --checkpoint $Output

Write-Host ""
Write-Host "checkpoint: $Output"
Write-Host "try: cargo run -p mini-llm-cli -- generate `"ROMEO:`" 200 0.7 --repetition-penalty 1.3 --checkpoint $Output"
