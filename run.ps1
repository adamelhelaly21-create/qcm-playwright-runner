param(
    [ValidateSet("long", "short")]
    [string]$Profile = "short",
    [ValidateSet("auto", "lmstudio", "orchestrator")]
    [string]$Backend = "auto",
    [Alias("Minutes")]
    [double]$MaxSessionMin = 120,
    [Alias("Duree", "Time")]
    [string]$Temps = "",
    [Alias("Heures")]
    [double]$Hours = 0,
    [string]$UrlContains = "",
    [string]$Model = "",
    [int]$ContextLength = 8192,
    [double]$MaxModelSizeGB = 7.5,
    [switch]$Vision,
    [switch]$StopEngineOnExit,
    [switch]$NoAdaptivePacing,
    [Alias("Redo")]
    [switch]$Relancer,
    [switch]$DryRun,
    [switch]$Remap,
    [switch]$CaptureLesson,
    [switch]$ResetContext,
    [switch]$Stats,
    [switch]$UnloadLLM,
    [switch]$VerboseLogs
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[INFO] Création du venv et installation des dépendances..." -ForegroundColor Cyan
    python -m venv venv
    & $venvPython -m pip install -r requirements.txt
}

$lms = "$env:USERPROFILE\.lmstudio\bin\lms.exe"

# Modes utilitaires immédiats (sans toucher à Chrome)
if ($Stats) {
    & $venvPython runner.py --stats
    exit $LASTEXITCODE
}

if ($UnloadLLM) {
    if (Test-Path $lms) {
        Write-Host "[INFO] Déchargement des modèles LM Studio..." -ForegroundColor Cyan
        & $lms unload --all
    }
    Write-Host "[INFO] Vérification / arrêt du moteur llama-server Orchestrator (:1235)..." -ForegroundColor Cyan
    & $venvPython orchestrator_bridge.py --stop
    exit 0
}

function Test-OrchestratorUp {
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:1235/health" -TimeoutSec 1
        return $true
    } catch { return $false }
}

function Get-LMStudioLoadedModels {
    param([string]$LmsExe)
    if (-not (Test-Path $LmsExe)) { return @() }
    try {
        $raw = & $LmsExe ps --json 2>$null | Out-String
        if (-not $raw -or $raw.Trim() -eq "[]") { return @() }
        $items = $raw | ConvertFrom-Json
        if ($items -isnot [System.Array]) { $items = @($items) }
        return $items | Where-Object { $_.type -eq "llm" }
    } catch {
        return @()
    }
}

function Select-LightModelFromLMStudio {
    param([string]$LmsExe, [double]$MaxGB)
    $raw = & $LmsExe ls --llm --json 2>$null | Out-String
    if (-not $raw) { return $null }
    $models = $raw | ConvertFrom-Json
    if ($models -isnot [System.Array]) { $models = @($models) }
    $maxBytes = $MaxGB * 1GB
    $minBytes = 1.0 * 1GB
    $excludedArch = @("qwen_image21", "ergo", "ggmlc")

    $candidates = $models | Where-Object {
        $_.sizeBytes -ge $minBytes -and
        $_.sizeBytes -le $maxBytes -and
        ($excludedArch -notcontains $_.architecture) -and
        ($_.modelKey -notmatch "image|embed|lora|abliterated-v1")
    }

    if (-not $candidates) { return $null }

    $pref9b = $candidates | Where-Object {
        $_.modelKey -match "9b|8b|7b" -or $_.paramsString -match "9B|8B|7B"
    } | Sort-Object -Property sizeBytes -Descending | Select-Object -First 1
    if ($pref9b) { return $pref9b }

    return ($candidates | Sort-Object -Property sizeBytes -Descending | Select-Object -First 1)
}

# 1. Préparation du backend LLM (respecte strictement : 1 seul LLM en RAM/VRAM à la fois)
$selectedModelId = $Model
$effectiveBackend = $Backend

if ($Backend -eq "auto" -and (Test-OrchestratorUp)) {
    Write-Host "[OK] Moteur llama-server Orchestrator déjà actif sur 127.0.0.1:1235 (réutilisation directe)." -ForegroundColor Green
    $effectiveBackend = "orchestrator"
}

if ($effectiveBackend -eq "orchestrator") {
    Write-Host "[INFO] Mode Orchestrator : délégation du démarrage/gestion llama-server MTP (:1235) à orchestrator_bridge.py." -ForegroundColor Cyan
} elseif (-not $CaptureLesson -and (Test-Path $lms)) {
    $maxBytes = $MaxModelSizeGB * 1GB
    $loaded = Get-LMStudioLoadedModels -LmsExe $lms

    if (-not $Model) {
        $heavy = $loaded | Where-Object { $_.sizeBytes -gt $maxBytes }
        foreach ($h in $heavy) {
            $gb = [math]::Round($h.sizeBytes / 1GB, 2)
            Write-Host "[INFO] Déchargement du modèle lourd '$($h.identifier)' ($gb Go)..." -ForegroundColor Yellow
            & $lms unload $h.identifier | Out-Null
        }
        $loaded = Get-LMStudioLoadedModels -LmsExe $lms
    }

    $serverUp = $false
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:1234/v1/models" -TimeoutSec 2
        $serverUp = $true
    } catch { $serverUp = $false }

    if (-not $serverUp) {
        Write-Host "[INFO] Démarrage du serveur LM Studio (port 1234)..." -ForegroundColor Cyan
        & $lms server start --port 1234 | Out-Null
    }

    if ($Model) {
        $match = $loaded | Where-Object { $_.identifier -eq $Model -or $_.modelKey -eq $Model } | Select-Object -First 1
        if ($match) {
            $selectedModelId = $match.identifier
            Write-Host "[OK] Modèle déjà chargé : $selectedModelId" -ForegroundColor Green
        } else {
            Write-Host "[INFO] Chargement de '$Model' (contexte $ContextLength)..." -ForegroundColor Cyan
            & $lms load $Model -c $ContextLength -y
            $selectedModelId = $Model
        }
    } else {
        $lightLoaded = $loaded | Where-Object { $_.sizeBytes -le $maxBytes } | Select-Object -First 1
        if ($lightLoaded) {
            $selectedModelId = $lightLoaded.identifier
            $gb = [math]::Round($lightLoaded.sizeBytes / 1GB, 2)
            Write-Host "[OK] Modèle léger déjà prêt : $selectedModelId ($gb Go, vision=$($lightLoaded.vision))" -ForegroundColor Green
        } else {
            $picked = Select-LightModelFromLMStudio -LmsExe $lms -MaxGB $MaxModelSizeGB
            if (-not $picked) {
                Write-Warning "Aucun modèle chat < $MaxModelSizeGB Go trouvé dans LM Studio. Essayez -Backend orchestrator ou -Model <id>."
                exit 1
            }
            $selectedModelId = $picked.modelKey
            $gb = [math]::Round($picked.sizeBytes / 1GB, 2)
            Write-Host "[INFO] Chargement du modèle léger '$selectedModelId' ($gb Go, contexte $ContextLength)..." -ForegroundColor Cyan
            & $lms load $selectedModelId -c $ContextLength -y
        }
    }
}

# 2. Vérifie que Chrome CDP écoute sur 9222, sinon le lance automatiquement
$cdpOk = $false
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:9222/json/version" -TimeoutSec 1
    $cdpOk = $true
} catch {
    $cdpOk = $false
}

if (-not $cdpOk) {
    Write-Host "[INFO] Chrome CDP non détecté sur 9222 : lancement de start_chrome.ps1..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "start_chrome.ps1")
    Write-Host "[ACTION] Ouvre ton formulaire QCM dans Chrome, puis appuie sur [Entrée] ici..." -ForegroundColor Green
    Read-Host | Out-Null
}

if ($CaptureLesson) {
    Write-Host "[INFO] Capture de la fiche de vocabulaire/leçon dans lesson_context.txt..." -ForegroundColor Cyan
    $capArgs = @("runner.py", "--capture-lesson")
    if ($UrlContains) { $capArgs += @("--url-contains", $UrlContains) }
    & $venvPython @capArgs
    exit $LASTEXITCODE
}

$runnerArgs = @("runner.py", "--auto", "--backend", $effectiveBackend, "--profile", $Profile)
if ($Temps -and $Temps.Trim()) {
    $runnerArgs += @("--duration", $Temps.Trim())
} elseif ($Hours -gt 0) {
    $computedMin = [math]::Round($Hours * 60, 2)
    $runnerArgs += @("--max-session-min", "$computedMin")
} else {
    $runnerArgs += @("--max-session-min", "$MaxSessionMin")
}
if ($selectedModelId -and $effectiveBackend -ne "orchestrator") { $runnerArgs += @("--model", $selectedModelId) }
if ($UrlContains) { $runnerArgs += @("--url-contains", $UrlContains) }
if ($Vision) { $runnerArgs += "--vision" }
if ($StopEngineOnExit) { $runnerArgs += "--stop-engine-on-exit" }
if ($NoAdaptivePacing) { $runnerArgs += "--no-adaptive-pacing" }
if ($Relancer) { $runnerArgs += "--redo" }
if ($DryRun) { $runnerArgs += "--dry-run" }
if ($Remap) { $runnerArgs += "--remap" }
if ($ResetContext) { $runnerArgs += "--reset-context" }
if ($VerboseLogs) { $runnerArgs += "--verbose" }

Write-Host "[INFO] Lancement autonome : python $($runnerArgs -join ' ')" -ForegroundColor Cyan
& $venvPython @runnerArgs
