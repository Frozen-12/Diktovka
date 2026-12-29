# Собирает «Диктовка.exe» (лаунчер) из launcher.cs.
# Нужен только csc.exe из встроенного в Windows .NET Framework 4.x — ничего скачивать не надо.
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { throw "Не найден csc.exe: $csc" }
$out = Join-Path (Split-Path $here -Parent) 'Диктовка.exe'
& $csc /nologo /target:winexe /optimize+ "/out:$out" "/win32icon:$here\icon.ico" /r:System.Windows.Forms.dll "$here\launcher.cs"
if ($LASTEXITCODE -ne 0) { throw 'csc.exe завершился с ошибкой' }
Write-Host "Готово: $out" -ForegroundColor Green
