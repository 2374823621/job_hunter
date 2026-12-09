[CmdletBinding()]
param(
    [string] $JobHunterPath = $env:JOBHUNTER_PATH,
    [ValidateRange(1, 65535)] [int] $Port = 8080
)

if (!$JobHunterPath) {
    throw '请用 -JobHunterPath 指定已安装的岗位服务目录，或设置 JOBHUNTER_PATH。只用模拟面试时请运行 deploy\start-local.ps1。'
}
& (Join-Path $PSScriptRoot 'deploy\start-local.ps1') -Port $Port -JobHunterPath $JobHunterPath
