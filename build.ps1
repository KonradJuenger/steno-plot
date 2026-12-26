$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $PSScriptRoot
uv sync --locked --group build
if ($LASTEXITCODE) {throw "uv sync failed"}
$python = ".venv/Scripts/python.exe"
& $python fetch_models.py
if ($LASTEXITCODE) {throw "Model setup failed"}
& $python -m pytest -q
if ($LASTEXITCODE) {throw "Tests failed"}
New-Item -ItemType Directory -Force build | Out-Null
& $python -c "from app import application,icon,INK; a=application(); assert icon('logo',INK).pixmap(128,128).save('build/pen.ico')"
& $python -m PyInstaller --noconfirm --windowed --onedir --name StenoPlot --icon build/pen.ico --collect-binaries moonshine_voice --collect-binaries sherpa_onnx --add-data "models:models" app.py
if ($LASTEXITCODE) {throw "Packaging failed"}
Copy-Item LICENSE dist/StenoPlot/
New-Item -ItemType Directory -Force dist/StenoPlot/docs | Out-Null
Copy-Item docs/handwriting.gif dist/StenoPlot/docs/
(Get-Content README.md -Raw) -replace '\(([\w.]+-LICENSE\.txt)\)', '(licenses/$1)' |
    Set-Content dist/StenoPlot/README.md -Encoding utf8 -NoNewline
$notices = New-Item -ItemType Directory -Force dist/StenoPlot/licenses
Copy-Item *-LICENSE.txt $notices
Get-ChildItem .venv/Lib/site-packages/*.dist-info -Directory | ForEach-Object {
    $package = $_.BaseName
    Get-ChildItem -LiteralPath $_.FullName -Recurse -File -Filter 'LICENSE*' | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $notices "$package-$($_.Name)")
    }
}
$check = Start-Process -FilePath 'dist/StenoPlot/StenoPlot.exe' -WindowStyle Hidden -ArgumentList '--check' -PassThru -Wait
if ($check.ExitCode) { throw "Frozen app checks failed" }
$archive = Join-Path $PSScriptRoot "dist/StenoPlot-Windows-x64.zip"
$temp = Join-Path $PSScriptRoot "dist/$([guid]::NewGuid()).zip"
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    (Resolve-Path 'dist/StenoPlot').Path, $temp,
    [System.IO.Compression.CompressionLevel]::Fastest, $true)
Move-Item -LiteralPath $temp -Destination $archive -Force
Write-Host "Verified and packaged $archive"
