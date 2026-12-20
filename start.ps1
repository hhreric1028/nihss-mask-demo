param(
    [int]$Port = 8765,
    [string]$Project = (Join-Path $env:USERPROFILE 'Desktop/MRI_project_v4/hybrid_lesion_prediction'),
    [string]$Python = (Join-Path $env:USERPROFILE 'anaconda3/envs/MRI_DWI/python.exe')
)

$ErrorActionPreference = 'Stop'
& $Python -B (Join-Path $PSScriptRoot 'server.py') --project $Project --port $Port --open
exit $LASTEXITCODE
