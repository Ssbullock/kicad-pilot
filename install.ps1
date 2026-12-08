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

# 3. Write ~/.kicad-pilot/config.json
$CfgDir = Join-Path $env:USERPROFILE ".kicad-pilot"
New-Item -ItemType Directory -Force -Path $CfgDir | Out-Null
@{ install_dir = $RepoDir; python = $VenvPy } | ConvertTo-Json | Set-Content (Join-Path $CfgDir "config.json") -Encoding UTF8

# 4. Install docked AI Chat plugin into KiCad 10.0 / 9.0 scripting/plugins
if (-not $McpOnly) {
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

# 5. Optional KiCadRoutingTools
if ($WithRouter) {
    $VendorDir = Join-Path $RepoDir "vendor"
    $KrtDir = Join-Path $VendorDir "KiCadRoutingTools"
    New-Item -ItemType Directory -Force -Path $VendorDir | Out-Null
    if (-not (Test-Path $KrtDir)) {
        git clone --depth 1 https://github.com/drandyhaas/KiCadRoutingTools.git $KrtDir
    }
}

Write-Host ""
Write-Host "KiCad Pilot is ready! Enable KiCad API in Preferences -> Plugins, then launch 'AI Chat' from Tools -> External Plugins."
