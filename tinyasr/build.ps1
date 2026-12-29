# Rebuilds tinyasr.dll (GPL-3.0-or-later) from the upstream source, pinned to the same revision
# as the model checksums in models.json. Requirements: git, internet. Rust is installed locally
# into a temporary folder if cargo is not already in PATH.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Rev  = 'b96f6cd1c8d98f86b74098f58cad70a89b64b7c6'   # github.com/dkaraush/tinyasr
$Here = $PSScriptRoot
$Work = Join-Path $env:TEMP 'diktovka-tinyasr-build'
$Src  = Join-Path $Work 'src'

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'git is required (add it to PATH)' }

# 1. Rust toolchain (GNU target for Windows needs no Visual Studio)
$env:RUSTUP_HOME = Join-Path $env:TEMP 'diktovka-rust\rustup'
$env:CARGO_HOME  = Join-Path $env:TEMP 'diktovka-rust\cargo'
$Cargo = Join-Path $env:CARGO_HOME 'bin\cargo.exe'
if (-not (Test-Path $Cargo)) {
    $Rustup = Join-Path $env:CARGO_HOME 'bin\rustup.exe'
    if (-not (Test-Path $Rustup)) {
        Write-Host 'Downloading rustup...'
        New-Item -ItemType Directory -Force -Path (Join-Path $env:CARGO_HOME 'bin') | Out-Null
        Invoke-WebRequest -Uri 'https://win.rustup.rs/x86_64' -OutFile "$env:CARGO_HOME\bin\rustup-init.exe" -UseBasicParsing
        & "$env:CARGO_HOME\bin\rustup-init.exe" -y --no-modify-path --profile minimal --default-host x86_64-pc-windows-gnu --default-toolchain stable
    }
}
$env:PATH = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:PATH

# 2. Upstream source at the pinned revision (models are not needed for the build)
if (-not (Test-Path (Join-Path $Src 'Cargo.toml'))) {
    Write-Host 'Fetching tinyasr source...'
    git init -q $Src
    git -C $Src remote add origin https://github.com/dkaraush/tinyasr.git
    git -C $Src sparse-checkout init --no-cone
    git -C $Src sparse-checkout set /Cargo.toml /LICENSE /LICENSE-EXCEPTION.md /README.md /include/ /src/
    git -C $Src fetch --depth=1 --filter=blob:none origin $Rev
    git -C $Src checkout -q FETCH_HEAD
}

# 3. The upstream crate builds only rlib + staticlib; we also need a Windows DLL with the C API
$Toml = Join-Path $Src 'Cargo.toml'
$Text = [IO.File]::ReadAllText($Toml)
if ($Text -notmatch 'cdylib') {
    $Text = $Text.Replace('crate-type = ["rlib", "staticlib"]', 'crate-type = ["rlib", "staticlib", "cdylib"]')
    [IO.File]::WriteAllText($Toml, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

# 4. Build and copy the artifacts used by Diktovka
Push-Location $Src
try {
    & $Cargo build --release --features c-api
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
Copy-Item (Join-Path $Src 'target\release\tinyasr.dll') (Join-Path $Here 'tinyasr.dll') -Force
Copy-Item (Join-Path $Src 'LICENSE') (Join-Path $Here 'LICENSE') -Force
if (Test-Path (Join-Path $Src 'LICENSE-EXCEPTION.md')) {
    Copy-Item (Join-Path $Src 'LICENSE-EXCEPTION.md') (Join-Path $Here 'LICENSE-EXCEPTION.md') -Force
}
Copy-Item (Join-Path $Src 'include\tinyasr.h') (Join-Path $Here 'tinyasr.h') -Force
Write-Host "Done: $(Join-Path $Here 'tinyasr.dll')" -ForegroundColor Green
