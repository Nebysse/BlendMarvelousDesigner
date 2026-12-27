# Build with the Blender executable for the target version. Use -Test for an isolated install.
[CmdletBinding()]
param(
    [string]$Blender = 'blender.exe',
    [switch]$Test,
    [switch]$Gpu,
    [switch]$Cpu
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'zhilan'
$dist = Join-Path $root 'dist'
$Blender = (Get-Command $Blender -CommandType Application -ErrorAction Stop).Source
$manifest = Get-Content -Raw -LiteralPath (Join-Path $source 'blender_manifest.toml')
if ($manifest -notmatch '(?m)^version\s*=\s*"([^"]+)"') { throw 'Missing extension version' }
$package = Join-Path $dist "zhilan-$($Matches[1])-windows-x64.zip"
$null = New-Item -ItemType Directory -Force -Path $dist

function Invoke-ZhilanBlender {
    & $Blender --background --offline-mode @args
    if ($LASTEXITCODE -ne 0) { throw "Blender failed ($LASTEXITCODE)" }
}

# Use a fresh profile, even if the workstation already has an active Zhilan installation.
$scratch = Join-Path $root ('build\check-' + [guid]::NewGuid().ToString('N'))
$backup = @{}
Push-Location -LiteralPath $root
try {
    foreach ($key in 'RESOURCES','CONFIG','SCRIPTS','EXTENSIONS','DATAFILES') {
        $var = "BLENDER_USER_$key"
        $backup[$var] = [Environment]::GetEnvironmentVariable($var)
        $folder = Join-Path $scratch $key.ToLowerInvariant()
        $null = New-Item -ItemType Directory -Force -Path $folder
        [Environment]::SetEnvironmentVariable($var, $folder)
    }
    $null = New-Item -ItemType Directory -Path (Join-Path $scratch 'extensions\user_default')
    Invoke-ZhilanBlender --factory-startup --command extension validate $source
    Invoke-ZhilanBlender --factory-startup --command extension build --source-dir $source --output-filepath $package
    Invoke-ZhilanBlender --factory-startup --command extension validate $package
    if ($Test -or $Gpu -or $Cpu) {
        $python = Get-ChildItem -LiteralPath (Split-Path -Parent $Blender) -Directory |
            Where-Object { $_.Name -match '^\d+\.\d+$' } |
            ForEach-Object { Join-Path $_.FullName 'python\bin\python.exe' } |
            Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if (!$python) { throw 'Bundled Blender Python not found' }
        & $python -B -m unittest discover -s tests
        if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
        Invoke-ZhilanBlender --factory-startup --command extension install-file -r user_default -e $package
        Invoke-ZhilanBlender --python-exit-code 1 --python tests/smoke.py
        Invoke-ZhilanBlender --python-exit-code 1 --python tests/preview_thickness.py
        Invoke-ZhilanBlender --python-exit-code 1 --python tests/fit_state.py
        Invoke-ZhilanBlender --python-exit-code 1 --python tests/fit_panels.py
        Invoke-ZhilanBlender --python-exit-code 1 --python tests/wardrobe_sync.py
        Invoke-ZhilanBlender --factory-startup --python-exit-code 1 --python tests/selected_sim.py
        Invoke-ZhilanBlender --python-exit-code 1 --python tests/fit_transfer.py
    }
    if ($Cpu) {
        Invoke-ZhilanBlender --factory-startup --python-exit-code 1 --python tests/simulate_cpu.py
    }
    if ($Gpu) {
        Invoke-ZhilanBlender --factory-startup --python-exit-code 1 --python tests/simulate.py
        $previousBackend = $env:ZHILAN_SELECTED_BACKEND
        try {
            $env:ZHILAN_SELECTED_BACKEND = 'GPU'
            Invoke-ZhilanBlender --factory-startup --python-exit-code 1 --python tests/selected_sim.py
        } finally {
            $env:ZHILAN_SELECTED_BACKEND = $previousBackend
        }
    }
    Get-FileHash -Algorithm SHA256 -LiteralPath $package
} finally {
    Pop-Location
    foreach ($var in $backup.Keys) { [Environment]::SetEnvironmentVariable($var, $backup[$var]) }
    $buildRoot = Join-Path $root 'build'
    if ((Test-Path -LiteralPath $scratch) -and (Resolve-Path -LiteralPath $scratch).Path -eq $scratch -and
        (Split-Path -Parent $scratch) -eq $buildRoot -and (Split-Path -Leaf $scratch) -match '^check-[0-9a-f]{32}$' -and
        -not ((Get-Item -LiteralPath $buildRoot).Attributes -band [IO.FileAttributes]::ReparsePoint) -and
        -not ((Get-Item -LiteralPath $scratch).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        Remove-Item -LiteralPath $scratch -Recurse -Force
    }
}
