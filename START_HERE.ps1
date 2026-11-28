<#
.SYNOPSIS
    01 | Set up and run the Titanic ML Streamlit app in one command.
.DESCRIPTION
    Run .\START_HERE.bat in PowerShell or double-click START_HERE.bat.
    Automatically chooses Python 3.14 / 3.13 / 3.12 / 3.11,
    creates .venv, installs compatible requirements, trains on a Kaggle
    data/train.csv when present, checks the model, and starts Streamlit.

    Never downloads or invents Kaggle data. If you already have a saved
    model but no CSV, it reuses your existing model after a smoke test.
#>

param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

function Step([string]$message) {
    Write-Host "`n==> $message" -ForegroundColor Cyan
}

function Run-Python([string[]]$arguments) {
    & $script:venvPython @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): python $($arguments -join ' ')"
    }
}

try {
    # 01.1 | Use existing virtualenv, or discover an installed supported Python.
    $venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPython)) {
        Step 'Find a compatible Python interpreter'
        $basePython = $null
        $baseArgs = @()
        if (Get-Command py -ErrorAction SilentlyContinue) {
            foreach ($version in @('3.14', '3.13', '3.12', '3.11')) {
                try {
                    & py "-$version" -c 'import sys; print(sys.version.split()[0])' 2>$null | Out-Null
                    if ($LASTEXITCODE -eq 0) {
                        $basePython = 'py'
                        $baseArgs = @("-$version")
                        Write-Host "Using Python $version (Windows launcher)"
                        break
                    }
                } catch {
                    # This Python version is not installed; try the next one.
                }
            }
        }
        if ($null -eq $basePython -and (Get-Command python -ErrorAction SilentlyContinue)) {
            try {
                & python -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)' 2>$null | Out-Null
                if ($LASTEXITCODE -eq 0) {
                    $basePython = 'python'
                    Write-Host 'Using python from PATH'
                }
            } catch {
                # Ignore a broken PATH entry; print installation instructions below.
            }
        }
        if ($null -eq $basePython) {
            throw 'Python 3.11–3.14 not found. Install Python 3.14 from python.org, then run START_HERE.bat again.'
        }
        Step 'Create a private .venv (no admin permissions needed)'
        & $basePython @baseArgs -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv.' }
    }

    # 01.2 | Always install into .venv; do NOT use global/user site-packages.
    Step 'Install pinned, Python-compatible packages'
    Run-Python -arguments @('-m', 'pip', 'install', '--upgrade', 'pip')
    Run-Python -arguments @('-m', 'pip', 'install', '-r', 'requirements.txt')

    # 01.3 | Train when Kaggle CSV is available; otherwise reuse a saved model.
    $datasetFile = Join-Path $projectRoot 'data\train.csv'
    $modelFile = Join-Path $projectRoot 'artifacts\model_pipeline.joblib'
    if (Test-Path -LiteralPath $datasetFile) {
        Step 'Train/retrain your model on the REAL Kaggle train.csv'
        Run-Python -arguments @('train.py')
    }
    elseif (Test-Path -LiteralPath $modelFile) {
        Write-Host 'Kaggle data/train.csv not present; keeping existing model artifact.' -ForegroundColor Yellow
    }
    else {
        Write-Host 'Kaggle data/train.csv and saved model are both missing.' -ForegroundColor Yellow
        Write-Host 'The web UI will open in setup mode. Add data/train.csv and rerun this file to train.'
    }

    # 01.4 | Verify environment + a real loaded-model prediction before launch.
    Step 'Check installed packages and model prediction'
    Run-Python -arguments @('verify_environment.py')

    # 01.5 | CI can run all setup checks without launching a web server.
    if ($CheckOnly) {
        Write-Host 'PASS: Setup and smoke checks completed (-CheckOnly).' -ForegroundColor Green
        exit 0
    }

    # 01.6 | Start the website (Streamlit usually opens a browser tab).
    Step 'Start Streamlit website: http://localhost:8501'
    Write-Host 'Press Ctrl+C in this window to stop the website.' -ForegroundColor Yellow
    Run-Python -arguments @('-m', 'streamlit', 'run', 'app.py')
}
catch {
    Write-Host "`n[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host 'See README.md and docs\DEPLOYMENT.md for troubleshooting.' -ForegroundColor Yellow
    exit 1
}
