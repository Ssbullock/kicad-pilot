Param(
    [switch]$WithRouter,
    [switch]$McpOnly
)

$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "==> Installing KiCad Pilot from: $RepoDir"

# 1. Create virtualenv
$VenvDir = Join-Path $RepoDir ".venv"
if (-not (Test-Path $VenvDir)) {
    Write-Host "==> Creating Python virtualenv (.venv)..."
    python -m venv $VenvDir
}
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip | Out-Null
Write-Host "==> Installing Python dependencies..."
& $VenvPy -m pip install -r (Join-Path $RepoDir "requirements.txt")

# 2. Verify MCP server
& $VenvPy -c "import sys; sys.path.insert(0, r'$RepoDir'); import mcp_server; from tools import ALL_TOOLS; print(f'    Loaded kicad-pilot MCP server ({len(ALL_TOOLS)} tools)')"

# 3. Install docked AI Chat plugin into KiCad 10.0 / 9.0 scripting/plugins
if (-not $McpOnly) {
    # Write ~/.kicad-pilot/config.json (only the plugin reads it)
    $CfgDir = Join-Path $env:USERPROFILE ".kicad-pilot"
    New-Item -ItemType Directory -Force -Path $CfgDir | Out-Null
    @{ install_dir = $RepoDir; python = $VenvPy } | ConvertTo-Json | Set-Content (Join-Path $CfgDir "config.json") -Encoding UTF8

    $PluginSrc = Join-Path $RepoDir "plugin\kicad_ai_chat_plugin.py"
    $DocsDir = [Environment]::GetFolderPath("MyDocuments")
    $InstalledAny = $false
    foreach ($ver in @("10.0", "9.0")) {
        $KicadVerDir = Join-Path $DocsDir "KiCad\$ver"
        if (Test-Path $KicadVerDir) {
            $DestDir = Join-Path $KicadVerDir "scripting\plugins"
            New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
            Copy-Item $PluginSrc (Join-Path $DestDir "kicad_ai_chat_plugin.py") -Force
            Write-Host "==> Installed docked 'AI Chat' plugin -> $DestDir\kicad_ai_chat_plugin.py"
            $InstalledAny = $true
        }
    }
    if (-not $InstalledAny) {
        Write-Host "NOTE: Copy $PluginSrc into Documents\KiCad\10.0\scripting\plugins\ manually."
    }
}

# 4. Optional KiCadRoutingTools
if ($WithRouter) {
    $VendorDir = Join-Path $RepoDir "vendor"
    $KrtDir = Join-Path $VendorDir "KiCadRoutingTools"
    $LockFile = Join-Path $RepoDir "router.lock"
    $Lock = @{}
    foreach ($line in Get-Content $LockFile) {
        if ($line -match '^\s*(KRT_[A-Z_]+)=(.*)$') { $Lock[$Matches[1]] = $Matches[2].Trim() }
    }
    $KrtRepo = if ($env:KRT_REPO) { $env:KRT_REPO } else { $Lock["KRT_REPO"] }
    $KrtCommit = if ($env:KRT_COMMIT) { $env:KRT_COMMIT } else { $Lock["KRT_COMMIT"] }
    $KrtTag = if ($env:KRT_TAG) { $env:KRT_TAG } else { $Lock["KRT_TAG"] }
    if ($KrtCommit -cnotmatch '^[0-9a-f]{40}$') {
        throw "router.lock must pin KRT_COMMIT to a full 40-char commit SHA (got: '$KrtCommit'). Refusing to install an unpinned KiCadRoutingTools."
    }

    function Invoke-Git { & git @args; if ($LASTEXITCODE -ne 0) { throw "git $($args -join ' ') failed ($LASTEXITCODE)" } }

    New-Item -ItemType Directory -Force -Path $VendorDir | Out-Null
    if (-not (Test-Path (Join-Path $KrtDir ".git"))) {
        if (Test-Path $KrtDir) { throw "$KrtDir exists but is not a git checkout; remove it and re-run." }
        Invoke-Git init -q $KrtDir
    }
    # -q keeps stderr empty on a fresh repo (no HEAD), so EAP=Stop in Windows PowerShell 5.1 won't trip.
    $Head = (& git -C $KrtDir rev-parse -q --verify HEAD)
    if ($Head -ne $KrtCommit) {
        if (& git -C $KrtDir status --porcelain --untracked-files=no) {
            throw "$KrtDir has local modifications; refusing to switch it to the pinned commit."
        }
        Write-Host "==> Fetching KiCadRoutingTools @ $($KrtCommit.Substring(0,12)) (pinned in router.lock)..."
        Invoke-Git -C $KrtDir fetch -q --depth 1 $KrtRepo $KrtCommit
        Invoke-Git -C $KrtDir -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
    }
    if ((& git -C $KrtDir rev-parse HEAD) -ne $KrtCommit) {
        throw "KiCadRoutingTools checkout does not match pinned commit $KrtCommit."
    }
    Write-Host "==> KiCadRoutingTools pinned at $KrtCommit"
    $KrtReq = Join-Path $KrtDir "requirements.txt"
    if (Test-Path $KrtReq) {
        # ortools is only for the router's bus step (awx/), which Pilot never runs; it needs protobuf 6, kicad-python needs <6.
        $FilteredReq = [System.IO.Path]::GetTempFileName()
        Get-Content $KrtReq | Where-Object { $_ -notmatch '^ortools' } | Set-Content $FilteredReq
        & $VenvPy -m pip install -r $FilteredReq
    }
    # Downloads the prebuilt grid_router binary for KRT_TAG; falls back to cargo if no binary matches.
    Write-Host "==> Installing KiCadRoutingTools Rust router module..."
    $BuildArgs = @((Join-Path $KrtDir "build_router.py"))
    if ($KrtTag) { $BuildArgs += @("--tag", $KrtTag) }
    Push-Location $KrtDir
    try { & $VenvPy @BuildArgs } finally { Pop-Location }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WARN: Router module install failed; autoroute tools will not work until it succeeds (install Rust from https://rustup.rs and re-run)."
    }
}

Write-Host ""
Write-Host "KiCad Pilot is ready! Enable KiCad API in Preferences -> Plugins, then launch 'AI Chat' from Tools -> External Plugins."
