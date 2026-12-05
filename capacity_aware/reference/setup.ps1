$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv --system-site-packages .venv
    if ($LASTEXITCODE -ne 0) { throw 'Creating the virtual environment failed.' }
}
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installing dependencies failed.' }
& '.\.venv\Scripts\python.exe' -c "import torch; print('torch',torch.__version__,'CUDA',torch.version.cuda,'available',torch.cuda.is_available()); assert torch.cuda.is_available(), 'Install CUDA PyTorch first'; print(torch.cuda.get_device_name(0)); print('compiled architectures',torch.cuda.get_arch_list()); print((torch.randn(32,32,device='cuda')@torch.randn(32,32,device='cuda')).shape)"
if ($LASTEXITCODE -ne 0) { throw 'CUDA verification failed. See README.md.' }
