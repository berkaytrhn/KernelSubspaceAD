# Copy the code the pod needs (extension/ and tools/prepare_visa.py) from this PC to a pod.
# Syncthing only carries results back, so code goes this way, with ssh/scp (built into Windows 11).
#
#     powershell -File extension\pod\push_code.ps1 -HostName 1.2.3.4 -Port 41234
#
# HostName and Port: the SSH address vast.ai shows for the instance. Do not push while a run is
# going on the pod: start_run.sh again afterwards (finished rows are kept).
param(
    [Parameter(Mandatory = $true)][string]$HostName,
    [int]$Port = 22,
    [string]$User = "root",
    [string]$Dest = "/workspace/KernelSubspaceAD"
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$archive = Join-Path $env:TEMP "ksad_code.tgz"

Push-Location $repo
try {
    tar.exe -czf $archive --exclude=__pycache__ --exclude=*.pyc extension tools/prepare_visa.py
    if ($LASTEXITCODE -ne 0) { throw "tar failed" }
} finally {
    Pop-Location
}
scp -P $Port $archive "${User}@${HostName}:/tmp/ksad_code.tgz"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }
ssh -p $Port "${User}@${HostName}" "mkdir -p $Dest && tar -xzf /tmp/ksad_code.tgz -C $Dest && rm /tmp/ksad_code.tgz && echo 'code copied to $Dest'"
if ($LASTEXITCODE -ne 0) { throw "ssh failed" }
Remove-Item $archive
