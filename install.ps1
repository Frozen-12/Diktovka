<#
.SYNOPSIS
    Установка «Диктовки»: окружение, зависимости, «Диктовка.exe» и ярлыки.

.DESCRIPTION
    Запускать из папки проекта (там, где лежит этот файл):
        powershell -ExecutionPolicy Bypass -File .\install.ps1

    Всё ставится рядом с проектом, в отдельные папки: uv\, python\, venv\, .cache\ —
    системный Python и pip не нужны и ничего в систему, кроме ярлыков, не пишется.
    Интернет нужен только при установке и при первой загрузке модели.

.PARAMETER NoGpu
    Не ставить библиотеки CUDA для Whisper на видеокарте NVIDIA (меньше качать).

.PARAMETER NoStartup
    Не добавлять ярлык в автозагрузку (в «Пуск» → «Автозагрузка»).

.PARAMETER NoShortcuts
    Не создавать ярлыки вообще (ни на рабочем столе, ни в автозагрузке).
#>
param(
    [switch]$NoGpu,
    [switch]$NoStartup,
    [switch]$NoShortcuts
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Root = $PSScriptRoot
Set-Location $Root

# 1. uv — менеджер пакетов и Python; кладём его в uv\ рядом с проектом
$UvDir = Join-Path $Root 'uv'
$UvExe = Join-Path $UvDir 'uv.exe'
if (-not (Test-Path $UvExe)) {
    Write-Host 'Скачиваю uv...'
    New-Item -ItemType Directory -Force -Path $UvDir | Out-Null
    $zip = Join-Path $env:TEMP 'uv-windows-x86_64.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath $UvDir -Force
    Remove-Item $zip -ErrorAction SilentlyContinue
    $found = Get-ChildItem -Path $UvDir -Recurse -Filter 'uv.exe' | Select-Object -First 1
    if (-not $found) { throw 'Не удалось распаковать uv.exe' }
    if ($found.DirectoryName -ne $UvDir) {
        Get-ChildItem -Path $found.DirectoryName -File | Move-Item -Destination $UvDir -Force
    }
}

# 2. Python 3.12 и venv — тоже внутри папки проекта
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root 'python'
$env:UV_CACHE_DIR = Join-Path $Root '.cache'
$VenvPy = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $VenvPy)) {
    Write-Host 'Создаю окружение Python 3.12...'
    & $UvExe venv venv --python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'uv venv завершился с ошибкой' }
}

# 3. Пакеты
Write-Host 'Ставлю пакеты...'
& $UvExe pip install --python $VenvPy -r (Join-Path $Root 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Не удалось поставить пакеты из requirements.txt' }
if (-not $NoGpu) {
    $gpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'NVIDIA' }
    if ($gpu) {
        Write-Host 'Найдена видеокарта NVIDIA — ставлю библиотеки CUDA для Whisper...'
        & $UvExe pip install --python $VenvPy -r (Join-Path $Root 'requirements-gpu.txt')
        if ($LASTEXITCODE -ne 0) { Write-Warning 'CUDA-библиотеки не поставились — Whisper будет считать на процессоре.' }
    } else {
        Write-Host 'Видеокарта NVIDIA не найдена — Whisper будет считать на процессоре.'
    }
}

# 4. «Диктовка.exe» — лаунчер (если ещё не собран)
$Exe = Join-Path $Root 'Диктовка.exe'
if (-not (Test-Path -LiteralPath $Exe)) {
    Write-Host 'Собираю «Диктовка.exe»...'
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'launcher\build.ps1')
    if (-not (Test-Path -LiteralPath $Exe)) { throw 'Не удалось собрать «Диктовка.exe» (нужен .NET Framework 4.x из Windows)' }
}

# 5. Ярлыки
if (-not $NoShortcuts) {
    $sh = New-Object -ComObject WScript.Shell
    $places = @([Environment]::GetFolderPath('Desktop'))
    if (-not $NoStartup) { $places += [Environment]::GetFolderPath('Startup') }
    foreach ($dir in $places) {
        $lnkPath = Join-Path $dir 'Диктовка.lnk'
        $lnk = $sh.CreateShortcut($lnkPath)
        $lnk.TargetPath = $Exe
        $lnk.WorkingDirectory = $Root
        $lnk.IconLocation = "$Exe,0"
        $lnk.Description = 'Диктовка — голосовой ввод (F8)'
        $lnk.Save()
        Write-Host "Ярлык: $lnkPath"
    }
}

Write-Host ''
Write-Host 'Готово! Запускайте «Диктовка.exe» или ярлык «Диктовка».' -ForegroundColor Green
Write-Host 'При первом запуске модель скачается сама (интернет нужен только для этого).'
