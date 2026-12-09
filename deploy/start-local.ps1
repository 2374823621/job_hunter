[CmdletBinding()]
param(
    [ValidateRange(1, 65535)] [int] $Port = 8080,
    [string] $JobHunterPath
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if ($JobHunterPath) {
    $jobHunter = (Resolve-Path -LiteralPath $JobHunterPath).Path
    $python = Join-Path $jobHunter '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
        throw '找不到岗位服务的 .venv。请先安装独立的 JobHunter 岗位服务。'
    }
}

function New-Secret {
    $bytes = [byte[]]::new(32)
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    ([BitConverter]::ToString($bytes) -replace '-', '').ToLowerInvariant()
}

function Write-NewFile($path, $content) {
    $stream = [IO.File]::Open($path, [IO.FileMode]::CreateNew)
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes($content)
        $stream.Write($bytes, 0, $bytes.Length)
    } finally { $stream.Dispose() }
}

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw 'Docker 命令失败，请确认 Docker Desktop 已启动并查看上方输出。' }
}

function Test-JobsApi {
    try {
        $response = Invoke-WebRequest -Uri 'http://127.0.0.1:7861/api/jobs/stats' -TimeoutSec 2 -UseBasicParsing -Headers @{ 'X-JobHunter-Gateway' = $env:JOBHUNTER_GATEWAY_TOKEN }
        return ($response.Content | ConvertFrom-Json).PSObject.Properties.Name -contains 'details_ready'
    } catch { return $false }
}

Push-Location $root
$keys = @('JOB_HUNTER_ENV_FILE', 'HTTP_BIND_ADDRESS', 'HTTP_PORT', 'JOBHUNTER_HOST', 'JOBHUNTER_PORT',
    'JOBHUNTER_OPEN_BROWSER', 'JOBHUNTER_JOBS_ONLY', 'JOBHUNTER_GATEWAY_TOKEN')
$previous = @{}
foreach ($key in $keys) { $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process') }
try {
    Invoke-Docker compose version
    $local = Join-Path $root '.env.local'
    if (!(Test-Path -LiteralPath $local)) {
        $jwt = New-Secret
        $db = New-Secret
        Write-NewFile $local (@"
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
JWT_SECRET=$jwt
POSTGRES_PASSWORD=$db
DATABASE_URL=postgresql+psycopg2://face_agent:$db@postgres:5432/face_agent
NEXT_PUBLIC_API_BASE=
GRAPH_RETRIEVAL_ENABLED=false
GRAPH_INCLUDE_DRAFTS=false
"@ + [Environment]::NewLine)
    }

    $env:JOB_HUNTER_ENV_FILE = '.env.local'
    $env:HTTP_BIND_ADDRESS = '127.0.0.1'
    $env:HTTP_PORT = [string] $Port

    $projectName = $env:COMPOSE_PROJECT_NAME
    if (!$projectName) {
        $localFiles = "$root\docker-compose.yml,$root\deploy\docker-compose.local.yml"
        foreach ($configFiles in $localFiles, "$localFiles,$root\deploy\docker-compose.jobs.yml") {
            $projectName = Invoke-Docker ps -a --filter "label=com.docker.compose.project.config_files=$configFiles" `
                --filter 'label=com.docker.compose.service=postgres' --format '{{.Label `com.docker.compose.project`}}'
            if ($projectName) { break }
        }
    }
    if (!$projectName) { $projectName = 'job_hunter-local' }
    $compose = @('compose', '--env-file', $local, '-p', $projectName, '-f', 'docker-compose.yml',
        '-f', 'deploy/docker-compose.local.yml', '--profile', 'bundled-db')

    if ($JobHunterPath) {
        $compose += @('-f', 'deploy/docker-compose.jobs.yml')
        $secretFile = Join-Path $root 'deploy\.env.jobhunter-gateway'
        if (!(Test-Path -LiteralPath $secretFile)) { Write-NewFile $secretFile (New-Secret) }
        $secret = [IO.File]::ReadAllText($secretFile).Trim()
        if ($secret -notmatch '^[a-f0-9]{64}$') { throw 'JobHunter 网关密钥格式有误。' }

        $env:JOBHUNTER_HOST = '0.0.0.0'
        $env:JOBHUNTER_PORT = '7861'
        $env:JOBHUNTER_OPEN_BROWSER = '0'
        $env:JOBHUNTER_JOBS_ONLY = '1'
        $env:JOBHUNTER_GATEWAY_TOKEN = $secret

        Invoke-Docker @compose up -d --wait postgres
        if (!(Test-JobsApi)) {
            Write-Host '启动 Windows 上的 JobHunter 岗位服务…'
            $process = Start-Process -FilePath $python -ArgumentList '-X','utf8','-m','src.web_app' -WorkingDirectory $jobHunter -WindowStyle Hidden -PassThru
            $ready = $false
            for ($attempt = 0; $attempt -lt 40; $attempt++) {
                if (Test-JobsApi) { $ready = $true; break }
                if ($process.HasExited) { break }
                Start-Sleep -Milliseconds 500
            }
            if (!$ready) { throw 'JobHunter 未在 7861 就绪。请检查岗位服务的日志。' }
        }
    }

    Invoke-Docker @compose up -d --build --wait --wait-timeout 180
    if ($JobHunterPath) {
        Invoke-Docker @compose exec -T nginx nginx -t
        Invoke-Docker @compose exec -T nginx sh -c 'wget -q --timeout=5 -O /dev/null --header "X-JobHunter-Gateway: $JOBHUNTER_GATEWAY_TOKEN" http://host.docker.internal:7861/api/jobs/stats'
        Write-Host "JobHunter 岗位工作台已就绪 http://127.0.0.1:$Port/jobs"
    } else {
        Write-Host "job_hunter 已就绪 http://127.0.0.1:$Port"
        Write-Host '注册后可使用示例简历，在「模型设置」填入自己的 API Key 后开始面试。'
    }
} finally {
    foreach ($key in $keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process') }
    Pop-Location
}
