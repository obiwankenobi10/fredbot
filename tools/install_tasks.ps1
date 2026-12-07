# Install (or reinstall) the two Companion scheduled tasks from the XML templates.
# Run as the interactive user (no elevation needed for per-user tasks).
$ErrorActionPreference = "Stop"
$home_ = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $home_ ".venv\Scripts\pythonw.exe"
$userid = whoami

foreach ($name in @("CompanionAgent", "CompanionHealthCheck")) {
    $template = Join-Path $home_ "tasks\$name.template.xml"
    $xml = (Get-Content $template -Raw) -replace "__USERID__", $userid `
                                        -replace "__PYTHONW__", $pythonw `
                                        -replace "__HOME__", $home_
    $tmp = Join-Path $env:TEMP "$name.xml"
    $xml | Out-File $tmp -Encoding Unicode
    schtasks /create /tn $name /xml $tmp /f | Out-Null
    Remove-Item $tmp
    Write-Host "installed task: $name"
}
schtasks /query /tn CompanionAgent /fo LIST | Select-String "TaskName|Status"
schtasks /query /tn CompanionHealthCheck /fo LIST | Select-String "TaskName|Status"
