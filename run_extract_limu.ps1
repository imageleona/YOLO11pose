# Run pose JSON extraction in conda env "yolo11pose" (CUDA PyTorch should be installed there).
# Default temporal downsampling: see DEFAULT_TARGET_FPS and --target-fps in extract_limu_pose_json.py
# Usage: .\run_extract_limu.ps1
#        .\run_extract_limu.ps1 --device 0
#        .\run_extract_limu.ps1 --device cpu
#        .\run_extract_limu.ps1 --target-fps 8
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    Write-Error "conda not on PATH. Open Anaconda PowerShell or run: conda init powershell"
}
conda run -n yolo11pose --no-capture-output python .\extract_limu_pose_json.py @args
