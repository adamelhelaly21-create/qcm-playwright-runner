param(
    [int]$Port = 9222,
    [string]$ProfileDir = (Join-Path $PSScriptRoot "chrome_profile"),
    [string]$Url = "about:blank"
)

$ErrorActionPreference = "Stop"

$chromeCandidates = @(
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
    "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
)

$chromePath = $chromeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $chromePath) {
    Write-Error "Google Chrome introuvable dans les chemins standards Windows. Indiquez le chemin manuellement."
    exit 1
}

if (-not (Test-Path $ProfileDir)) {
    New-Item -ItemType Directory -Path $ProfileDir -Force | Out-Null
}

# Vérifie si le port CDP est déjà actif
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/version" -TimeoutSec 1
    Write-Host "[INFO] Un Chrome avec CDP écoute déjà sur http://127.0.0.1:$Port." -ForegroundColor Yellow
    exit 0
} catch {
    # Port libre, on lance Chrome
}

$chromeArgs = @(
    "--remote-debugging-port=$Port",
    "--user-data-dir=$ProfileDir",
    "--no-first-run",
    "--no-default-browser-check",
    $Url
)

Write-Host "[INFO] Lancement de Chrome (CDP port $Port)..." -ForegroundColor Cyan
Write-Host "       Binaire : $chromePath"
Write-Host "       Profil  : $ProfileDir"

Start-Process -FilePath $chromePath -ArgumentList $chromeArgs

# Attend que l'endpoint CDP réponde
$ready = $false
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Milliseconds 300
    try {
        $version = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/version" -TimeoutSec 1
        Write-Host "[OK] CDP prêt : $($version.Browser) sur http://127.0.0.1:$Port" -ForegroundColor Green
        $ready = $true
        break
    } catch {
        # En attente
    }
}

if (-not $ready) {
    Write-Warning "Chrome a été lancé mais l'endpoint CDP http://127.0.0.1:$Port/json/version ne répond pas encore."
}
