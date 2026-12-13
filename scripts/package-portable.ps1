<#
.SYNOPSIS
  Build a portable Round3DSplat zip layout for Windows.

.DESCRIPTION
  Compiles release binaries, copies them into dist/Round3DSplat-win64/,
  stages a runtime/ tree (ffmpeg, COLMAP + DLLs, Python/venv, gsplat worker),
  and optionally zips the result. Tool binaries under runtime/ are not
  downloaded — populate them from your host install (see docs/portable-build.md).

.PARAMETER Configuration
  Cargo profile to build (default: release).

.PARAMETER OutDir
  Output folder (default: <repo>/dist/Round3DSplat-win64).

.PARAMETER SkipBuild
  Skip cargo build; only stage existing target/<Configuration> binaries.

.PARAMETER Zip
  Also write <OutDir>.zip next to the folder.

.PARAMETER Ffmpeg
  Optional path to ffmpeg.exe to copy into runtime/.

.PARAMETER Colmap
  Optional path to colmap.exe; copies the exe plus sibling *.dll into runtime/bin/.

.PARAMETER PythonDir
  Optional Python install / venv root to copy into runtime/python/.
  Prefer a self-contained embeddable/venv already holding torch+gsplat.
  Use -PythonJunction to junction instead of copying (faster / saves disk).

.PARAMETER PythonJunction
  Create a directory junction at runtime/python → PythonDir instead of a full copy.

.PARAMETER GsplatExamples
  Optional path to a gsplat repo `examples/` directory. When set, refreshes
  runtime/workers/gsplat/examples/ (and the repo workers/gsplat/examples when
  present). Defaults to the vendored workers/gsplat/examples shipped in-tree.

.EXAMPLE
  .\scripts\package-portable.ps1 -Zip

.EXAMPLE
  .\scripts\package-portable.ps1 -Zip `
    -Ffmpeg C:\Tools\ffmpeg\bin\ffmpeg.exe `
    -Colmap C:\Users\sojii\Tools\colmap-4.2.1-cuda\bin\colmap.exe `
    -PythonDir C:\path\to\.venv -PythonJunction
#>
[CmdletBinding()]
param(
    [ValidateSet("release", "debug")]
    [string]$Configuration = "release",
    [string]$OutDir = "",
    [switch]$SkipBuild,
    [switch]$Zip,
    [string]$Ffmpeg = "",
    [string]$Colmap = "",
    [string]$PythonDir = "",
    [switch]$PythonJunction,
    [string]$GsplatExamples = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "dist\Round3DSplat-win64"
}
$OutDir = [System.IO.Path]::GetFullPath($OutDir)
$RepoRootFull = [System.IO.Path]::GetFullPath($RepoRoot)
$OutDirRoot = [System.IO.Path]::GetPathRoot($OutDir)

Write-Host "Repo:    $RepoRoot"
Write-Host "OutDir:  $OutDir"
Write-Host "Profile: $Configuration"

# Cargo has no `--debug`; debug/dev is the default profile.
$CargoArgs = @(
    "build",
    "-p", "splat-app",
    "--bin", "splat-app",
    "--bin", "splat-cli"
)
if ($Configuration -eq "release") {
    $CargoArgs += "--release"
}
# debug → target\debug (Cargo profile name is "dev", output dir is "debug")
$TargetProfileDir = if ($Configuration -eq "release") { "release" } else { "debug" }

if (-not $SkipBuild) {
    Push-Location $RepoRoot
    try {
        & cargo @CargoArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}

# Honor CARGO_TARGET_DIR (D:\_CursorProjects\cargo-target on the 5090 host).
$CargoTargetRoot = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $RepoRoot "target" }
$TargetDir = Join-Path $CargoTargetRoot $TargetProfileDir
$GuiExe = Join-Path $TargetDir "splat-app.exe"
$CliExe = Join-Path $TargetDir "splat-cli.exe"
foreach ($exe in @($GuiExe, $CliExe)) {
    if (-not (Test-Path $exe)) {
        throw "Missing binary: $exe (build first or drop -SkipBuild)"
    }
}

# Guard: never wipe the repo root, a drive root, or a path outside a sane tree.
if (
    $OutDir -eq $RepoRootFull -or
    $OutDir -eq $OutDirRoot -or
    $OutDir.Length -lt ($OutDirRoot.Length + 3)
) {
    throw "Refusing to remove unsafe OutDir: $OutDir"
}
function Unlink-JunctionsUnder {
    # PS 5.1 Remove-Item -Recurse follows junctions and can wipe the target tree
    # (e.g. a host venv). Unlink reparse points non-recursively first.
    # Walk directories ourselves and NEVER descend into a reparse point — otherwise
    # Get-ChildItem -Recurse enumerates (and later tools may delete) the junction target.
    param([Parameter(Mandatory = $true)][string]$Root)
    if (-not (Test-Path -LiteralPath $Root)) { return }
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($Root)
    $reparse = New-Object System.Collections.Generic.List[string]
    while ($stack.Count -gt 0) {
        $dir = $stack.Pop()
        Get-ChildItem -LiteralPath $dir -Force -ErrorAction SilentlyContinue | ForEach-Object {
            $isReparse = [bool]($_.Attributes -band [IO.FileAttributes]::ReparsePoint)
            if ($isReparse) {
                [void]$reparse.Add($_.FullName)
            } elseif ($_.PSIsContainer) {
                $stack.Push($_.FullName)
            }
        }
    }
    $reparse |
        Sort-Object { $_.Length } -Descending |
        ForEach-Object {
            Write-Host "Unlinking junction $_"
            # Non-recursive: removes the link only, not the target.
            cmd /c "rmdir `"$_`""
            if ($LASTEXITCODE -ne 0) {
                Remove-Item -LiteralPath $_ -Force -ErrorAction Stop
            }
        }
}

if (Test-Path -LiteralPath $OutDir) {
    Write-Host "Removing existing OutDir…"
    Unlink-JunctionsUnder -Root $OutDir
    Remove-Item -LiteralPath $OutDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Runtime = Join-Path $OutDir "runtime"
New-Item -ItemType Directory -Force -Path @(
    $Runtime,
    (Join-Path $Runtime "bin"),
    (Join-Path $Runtime "python"),
    (Join-Path $Runtime "workers")
) | Out-Null

Copy-Item $GuiExe (Join-Path $OutDir "Round3DSplat.exe")
Copy-Item $CliExe (Join-Path $OutDir "splat-cli.exe")

# Stage gsplat worker sources (small; CUDA deps stay in runtime/python).
$WorkerSrc = Join-Path $RepoRoot "workers\gsplat"
$WorkerDst = Join-Path $Runtime "workers\gsplat"
if (-not (Test-Path $WorkerSrc)) {
    throw "Missing workers/gsplat at $WorkerSrc"
}
Copy-Item -Recurse $WorkerSrc $WorkerDst
Write-Host "Staged workers/gsplat -> $WorkerDst"

# Stage live-status MCP server (stdlib; talks to loopback HTTP / live_status.json).
$McpSrc = Join-Path $RepoRoot "workers\mcp"
$McpDst = Join-Path $Runtime "mcp"
if (Test-Path -LiteralPath $McpSrc) {
    if (Test-Path -LiteralPath $McpDst) {
        Remove-Item -LiteralPath $McpDst -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $McpDst | Out-Null
    Get-ChildItem -LiteralPath $McpSrc -File -Filter "*.py" | ForEach-Object {
        Copy-Item -Force $_.FullName (Join-Path $McpDst $_.Name)
    }
    Write-Host "Staged workers/mcp -> $McpDst"
} else {
    Write-Warning "Missing workers/mcp at $McpSrc — skipping MCP stage"
}

# Ensure gsplat examples/ (simple_trainer.py + datasets/) are bundled.
# The pip wheel omits examples/; GPU train needs them beside the worker.
function Copy-GsplatExamples {
    param(
        [Parameter(Mandatory = $true)][string]$SourceExamples,
        [Parameter(Mandatory = $true)][string]$DestExamples
    )
    if (-not (Test-Path -LiteralPath (Join-Path $SourceExamples "simple_trainer.py"))) {
        throw "GsplatExamples missing simple_trainer.py: $SourceExamples"
    }
    if (Test-Path -LiteralPath $DestExamples) {
        Remove-Item -LiteralPath $DestExamples -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $DestExamples | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $DestExamples "datasets") | Out-Null
    foreach ($name in @(
            "simple_trainer.py",
            "utils.py",
            "lib_bilagrid.py",
            "gsplat_viewer.py",
            "requirements.txt",
            "README.md"
        )) {
        $srcFile = Join-Path $SourceExamples $name
        if (Test-Path -LiteralPath $srcFile) {
            Copy-Item -Force $srcFile (Join-Path $DestExamples $name)
        }
    }
    $srcDatasets = Join-Path $SourceExamples "datasets"
    if (Test-Path -LiteralPath $srcDatasets) {
        Get-ChildItem -LiteralPath $srcDatasets -File -Filter "*.py" | ForEach-Object {
            Copy-Item -Force $_.FullName (Join-Path $DestExamples "datasets\$($_.Name)")
        }
    }
}

$VendoredExamples = Join-Path $WorkerSrc "examples"
$ExamplesSrc = if ($GsplatExamples) {
    if (-not (Test-Path -LiteralPath $GsplatExamples)) {
        throw "GsplatExamples not found: $GsplatExamples"
    }
    (Resolve-Path -LiteralPath $GsplatExamples).Path
} elseif (Test-Path -LiteralPath (Join-Path $VendoredExamples "simple_trainer.py")) {
    $VendoredExamples
} else {
    throw "Missing workers/gsplat/examples/simple_trainer.py — vendor gsplat examples or pass -GsplatExamples"
}
$ExamplesDst = Join-Path $WorkerDst "examples"
Copy-GsplatExamples -SourceExamples $ExamplesSrc -DestExamples $ExamplesDst
Write-Host "Staged gsplat examples -> $ExamplesDst"
if (-not (Test-Path -LiteralPath (Join-Path $ExamplesDst "simple_trainer.py"))) {
    throw "Failed to stage simple_trainer.py under $ExamplesDst"
}
if (-not (Test-Path -LiteralPath (Join-Path $ExamplesDst "datasets"))) {
    throw "Failed to stage examples/datasets under $ExamplesDst"
}

function Copy-OptionalTool {
    param([string]$Source, [string]$Destination)
    if (-not $Source) { return }
    if (-not (Test-Path $Source)) {
        Write-Warning "Skip missing tool: $Source"
        return
    }
    $destDir = Split-Path -Parent $Destination
    if (-not (Test-Path $destDir)) {
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    }
    Copy-Item -Force $Source $Destination
    Write-Host "Copied $(Split-Path -Leaf $Source) -> $Destination"
}

function Copy-FfmpegTree {
    param([string]$Source)
    if (-not $Source) { return }
    if (-not (Test-Path $Source)) {
        Write-Warning "Skip missing ffmpeg: $Source"
        return
    }
    $destExe = Join-Path $Runtime "ffmpeg.exe"
    Copy-Item -Force $Source $destExe
    Write-Host "Copied ffmpeg.exe -> $destExe"
    # Some builds ship companion DLLs beside the exe (static Gyan builds often have none).
    $srcDir = Split-Path -Parent (Resolve-Path $Source).Path
    $dllCount = 0
    Get-ChildItem -LiteralPath $srcDir -Filter "*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -Force $_.FullName (Join-Path $Runtime $_.Name)
        $dllCount++
    }
    if ($dllCount -gt 0) {
        Write-Host "Copied $dllCount ffmpeg sibling DLL(s) into runtime/"
    }
}

function Copy-ColmapTree {
    param([string]$Source)
    if (-not $Source) { return }
    if (-not (Test-Path $Source)) {
        Write-Warning "Skip missing COLMAP: $Source"
        return
    }
    $binDir = Join-Path $Runtime "bin"
    if (-not (Test-Path $binDir)) {
        New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    }
    $destExe = Join-Path $binDir "colmap.exe"
    Copy-Item -Force $Source $destExe
    Write-Host "Copied colmap.exe -> $destExe"
    # COLMAP CUDA builds need dozens of sibling DLLs (Qt, CUDA, OpenImageIO, …).
    $srcDir = Split-Path -Parent (Resolve-Path $Source).Path
    $dllCount = 0
    Get-ChildItem -LiteralPath $srcDir -Filter "*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -Force $_.FullName (Join-Path $binDir $_.Name)
        $dllCount++
    }
    Write-Host "Copied $dllCount COLMAP sibling DLL(s) into runtime/bin/"
}

Copy-FfmpegTree -Source $Ffmpeg
Copy-ColmapTree -Source $Colmap

if ($PythonDir) {
    if (-not (Test-Path $PythonDir)) {
        throw "PythonDir not found: $PythonDir"
    }
    $PyDst = Join-Path $Runtime "python"
    if (Test-Path $PyDst) {
        # Placeholder dir from staging above — or a leftover junction. Never
        # Remove-Item -Recurse a junction (PS 5.1 follows it into the target).
        $pyItem = Get-Item -LiteralPath $PyDst -Force
        if ($pyItem.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            Write-Host "Unlinking existing python junction $PyDst"
            cmd /c "rmdir `"$PyDst`""
            if ($LASTEXITCODE -ne 0) {
                Remove-Item -LiteralPath $PyDst -Force
            }
        } else {
            Remove-Item -LiteralPath $PyDst -Recurse -Force
        }
    }
    $PySrc = (Resolve-Path $PythonDir).Path
    if ($PythonJunction) {
        Write-Host "Junction runtime/python -> $PySrc"
        New-Item -ItemType Junction -Path $PyDst -Target $PySrc | Out-Null
    } else {
        Write-Host "Copying Python tree from $PySrc (may take a while)…"
        Copy-Item -Recurse $PySrc $PyDst
    }
    $pyExeCandidates = @(
        (Join-Path $PyDst "python.exe"),
        (Join-Path $PyDst "Scripts\python.exe"),
        (Join-Path $PyDst "bin\python3"),
        (Join-Path $PyDst "bin\python")
    )
    $foundPy = $pyExeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $foundPy) {
        Write-Warning "PythonDir staged but no python.exe found under runtime/python — check layout"
    } else {
        Write-Host "Python ready: $foundPy"
    }
}

# Placeholder README inside the portable folder.
@"
Round3DSplat portable layout (win64)
====================================

Binaries:
  Round3DSplat.exe   GUI
  splat-cli.exe      console CLI

Runtime discovery order:
  1) CLI overrides (--python, …)
  2) ROUND3DSPLAT_* env vars
  3) runtime/ beside this exe (ffmpeg.exe, bin/colmap.exe + DLLs, python/, workers/gsplat/, mcp/)
  4) PATH (ffmpeg / COLMAP only)

Live status (GUI):
  HTTP 127.0.0.1:47321 (ROUND3DSPLAT_STATUS_PORT; fail-soft if busy)
  <exe_dir>/runtime_state/live_status.json
  MCP: runtime/mcp/round3dsplat_mcp.py (stdio)

Populate missing tools from your host install, then run Round3DSplat.exe.
See docs/portable-build.md in the source repo for full instructions.
"@ | Set-Content -Encoding UTF8 (Join-Path $OutDir "README-portable.txt")

# Empty marker so runtime/ always exists even without optional tools.
New-Item -ItemType File -Force -Path (Join-Path $Runtime ".keep") | Out-Null

Write-Host "Staged portable tree at $OutDir"

if ($Zip) {
    $ZipPath = "$OutDir.zip"
    if (Test-Path $ZipPath) {
        Remove-Item -Force $ZipPath
    }
    # Junctions / reparse points are not always zip-friendly; Compress-Archive
    # follows them as files when possible. Prefer -PythonJunction only for local smoke.
    Compress-Archive -Path $OutDir -DestinationPath $ZipPath
    Write-Host "Wrote $ZipPath"
}

Write-Host "Done."
