# 一把启动/检查三个进程：滴滴技能(8100)、跑腿技能(8101)、语音网关(8000)。
# 用法：
#   .\tools\run_services.ps1            启动缺的（已在跑的跳过）
#   .\tools\run_services.ps1 -Status    只看端口与进程
#   .\tools\run_services.ps1 -Restart   全部重启
param(
    [switch]$Status,
    [switch]$Restart
)

$server = Split-Path -Parent $PSScriptRoot
$repo = Split-Path -Parent $server
$didi = Join-Path (Split-Path -Parent $repo) "Didi"
$logs = Join-Path $server "logs"
New-Item -ItemType Directory -Force $logs | Out-Null

$python = "C:\Python314\python.exe"
$didiPython = Join-Path $didi ".venv\Scripts\python.exe"

$services = @(
    @{ Name = "didi";    Port = 8100; Dir = $didi;   Exe = $didiPython; Args = @("-u", "-m", "didi_taxi.server") }
    @{ Name = "courier"; Port = 8101; Dir = $server; Exe = $python;     Args = @("-u", "-m", "skills.courier.service") }
    @{ Name = "gateway"; Port = 8000; Dir = $server; Exe = $python;     Args = @("-u", "app.py") }
)

function Get-Owner([int]$Port) {
    $conn = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
    if ($conn) { return $conn[0].OwningProcess }
    return $null
}

function Show-Status {
    foreach ($svc in $services) {
        $owner = Get-Owner $svc.Port
        if ($owner) {
            "{0,-8} {1}  PID {2}" -f $svc.Name, $svc.Port, $owner
        } else {
            "{0,-8} {1}  未启动" -f $svc.Name, $svc.Port
        }
    }
}

if ($Status) {
    Show-Status
    return
}

foreach ($svc in $services) {
    $owner = Get-Owner $svc.Port
    if ($Restart -and $owner) {
        Write-Host "停止 $($svc.Name)（PID $owner）"
        Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 1
        $owner = $null
    }
    if ($owner) {
        Write-Host "$($svc.Name) 已在运行（PID $owner），跳过"
        continue
    }
    $out = Join-Path $logs "$($svc.Name).log"
    $err = Join-Path $logs "$($svc.Name).err.log"
    Write-Host "启动 $($svc.Name)：$($svc.Exe) $($svc.Args -join ' ')"
    Start-Process -FilePath $svc.Exe -ArgumentList $svc.Args `
        -WorkingDirectory $svc.Dir -WindowStyle Hidden `
        -RedirectStandardOutput $out -RedirectStandardError $err
    # 等端口起来再下一个：网关启动时会连滴滴/跑腿，先起技能进程更稳
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        if (Get-Owner $svc.Port) { break }
    }
}

Start-Sleep -Seconds 2
Show-Status
