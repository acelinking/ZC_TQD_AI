# NOTE: keep this file ASCII-only. Windows PowerShell 5 reads .ps1 as ANSI when
# there is no BOM, so Chinese comments can break parsing.
$env:PYTHONIOENCODING = "utf-8"
$dir = "c:\Users\admin\Trae\ZC_TQD_AI\server"

# gateway.log is written by the app itself (UTF-8, append + rotation), so a
# restart no longer wipes the evidence of the previous run. Here we only keep
# the raw stderr/access streams in separate files for crash triage.
$proc = Start-Process -FilePath "C:\Python314\python.exe" -ArgumentList "-u","app.py" -WorkingDirectory $dir -RedirectStandardOutput "$dir\gateway.access.log" -RedirectStandardError "$dir\gateway.stderr.log" -PassThru
$proc.WaitForExit()
