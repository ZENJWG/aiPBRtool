param(
    [switch]$Minimal,
    [switch]$Marigold,
    [switch]$Sam3
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$portable = Join-Path $root 'ComfyUI_windows_portable'
$python = Join-Path $portable 'python_embeded\python.exe'
$cache = Join-Path $root '.setup-cache'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
try {
    if (-not (Test-Path -LiteralPath $python)) {
        if (Test-Path -LiteralPath $portable) { throw "Incomplete ComfyUI portable directory. Repair it or move it aside before rerunning setup." }
        $url = 'https://github.com/Comfy-Org/ComfyUI/releases/latest/download/ComfyUI_windows_portable_nvidia.7z'
        $archive = Join-Path $cache 'ComfyUI_windows_portable_nvidia.7z'
        if (-not (Test-Path -LiteralPath $archive)) {
            Write-Host 'Downloading ComfyUI Portable (NVIDIA)...'
            $partial = "$archive.part"
            & curl.exe --fail --location --retry 3 --output $partial $url
            if ($LASTEXITCODE -ne 0) { throw 'ComfyUI download failed.' }
            Move-Item -LiteralPath $partial -Destination $archive -Force
        }
        $stage = Join-Path $cache ('extract-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $stage | Out-Null
        try {
            $seven = Get-Command 7z.exe -ErrorAction SilentlyContinue
            $sevenPath = if ($seven) { $seven.Source } else { Join-Path $env:ProgramFiles '7-Zip\7z.exe' }
            if (Test-Path -LiteralPath $sevenPath) {
                & $sevenPath x $archive "-o$stage" -y
            } else {
                & tar.exe -xf $archive -C $stage
            }
            if ($LASTEXITCODE -ne 0) { throw 'Extraction failed. Install 7-Zip or remove a damaged cached archive and retry.' }
            $found = @(Get-ChildItem -LiteralPath $stage -Filter python.exe -File -Recurse | Where-Object { $_.Directory.Name -eq 'python_embeded' -and (Test-Path (Join-Path $_.Directory.Parent.FullName 'ComfyUI')) })
            if ($found.Count -ne 1) { throw 'Expected one ComfyUI portable runtime in the downloaded archive.' }
            Move-Item -LiteralPath $found[0].Directory.Parent.FullName -Destination $portable
            Remove-Item -LiteralPath $archive -Force
        } finally { Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue }
    }
    if (-not (Test-Path -LiteralPath $python)) { throw 'Embedded Python was not found.' }
    $modelArgs = @()
    if ($Minimal) { $modelArgs += '--minimal' }
    if ($Marigold) { $modelArgs += '--marigold' }
    if ($Sam3) { $modelArgs += '--sam3' }
    & $python -I (Join-Path $root 'setup_models.py') @modelArgs
    if ($LASTEXITCODE -ne 0) { throw 'Dependency/model setup failed. See the error above and docs/setup.md.' }
    Write-Host 'pbrtools setup complete. Run pbr_batch.bat --help to begin.'
    exit 0
} catch {
    Write-Error -ErrorAction Continue $_
    exit 1
}
