<#
CO326 FL PdM project: start the whole plant with one command.

  .\run_stack.ps1 -Setup            first time only: makes .env with random secrets
  .\run_stack.ps1                   Docker services + gateway + monitor + 2 replay machines
  .\run_stack.ps1 -Count 30         each machine sends 30 windows, then everything stops
  .\run_stack.ps1 -Machines "M1=data\replay\K001_N15_M07_F10.npz","M3=data\replay\KI04_N15_M07_F10.npz"
  .\run_stack.ps1 -NoDocker         use a broker you started yourself
  .\run_stack.ps1 -StopDocker       also stop the Docker services at the end

Ctrl+C stops all the Python processes. The Docker services keep running
(so InfluxDB keeps its data) unless you add -StopDocker.
Logs: results\runs\<time>\gateway.log, monitor.log, M1.log, ...
#>
param(
    [string[]]$Machines = @("M1=data\replay\K001_N15_M07_F10.npz", "M2=data\replay\KA04_N15_M07_F10.npz"),
    [int]$Count = 0,
    [switch]$Setup,
    [switch]$NoDocker,
    [switch]$NoMonitor,
    [switch]$StopDocker,
    [string]$Tag = (Get-Date -Format "yyyyMMdd_HHmmss")
)

# "Continue": in Windows PowerShell 5.1, "Stop" turns any stderr text of docker into an error.
# We check $LASTEXITCODE ourselves and throw clear messages instead.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
# Accept both "M1=a.npz","M2=b.npz" and "M1=a.npz,M2=b.npz"
$Machines = @($Machines | ForEach-Object { $_ -split "," } | Where-Object { $_ })

function Test-Port([int]$Port) {
    $c = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $c.BeginConnect("127.0.0.1", $Port, $null, $null)
        return ($iar.AsyncWaitHandle.WaitOne(500) -and $c.Connected)
    } catch {
        return $false
    } finally {
        $c.Close()
    }
}

function Get-DotEnv([string]$Key) {
    if (-not (Test-Path .env)) { return $null }
    $line = Get-Content .env | Where-Object { $_ -match "^\s*$Key=" } | Select-Object -First 1
    if ($line) { return ($line -split "=", 2)[1].Trim() }
    return $null
}

function New-Secret([int]$Bytes) {
    $b = New-Object byte[] $Bytes
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
    return ([Convert]::ToBase64String($b) -replace "[^A-Za-z0-9]", "")
}

# ---------- first time setup ----------
if ($Setup) {
    if (Test-Path .env) {
        Write-Host "[stack] .env already exists, keeping it."
    } else {
        $lines = @("INFLUX_USER=admin", "INFLUX_PASSWORD=$(New-Secret 18)", "INFLUX_TOKEN=$(New-Secret 36)",
                   "CO326_TLS=1", "MQTT_CONF=mosquitto_secure.conf")
        Set-Content -Encoding ascii .env $lines -ErrorAction Stop
        Write-Host "[stack] made .env with random InfluxDB password and token."
    }
    if (-not (Test-Path .gitignore) -or -not (Select-String -Path .gitignore -Pattern "^\.env$" -Quiet)) {
        Add-Content -Encoding ascii .gitignore ".env"
        Write-Host "[stack] added .env to .gitignore."
    }
    Write-Host "[stack] setup done. Now run: .\run_stack.ps1"
    return
}

# ---------- broker port: 8883 with TLS (Phase 7), 1883 plain ----------
$secure = (Get-DotEnv "CO326_TLS") -in @("1", "true", "yes", "on")
if ($env:CO326_TLS) { $secure = $env:CO326_TLS -in @("1", "true", "yes", "on") }
$mqttPort = if ($secure) { 8883 } else { 1883 }
if ($secure -and -not (Test-Path "security\certs\ca.crt")) { throw "Secure mode is on but there are no certificates. Run: python scripts\make_certs.py" }
Write-Host "[stack] MQTT mode: $(if ($secure) { 'TLS with client certificates, port 8883' } else { 'plain, port 1883' })"

# ---------- Docker services ----------
if (-not $NoDocker) {
    if (-not (Test-Path .env)) { throw "No .env file. Run .\run_stack.ps1 -Setup first." }
    docker info *> $null
    if ($LASTEXITCODE -ne 0) { throw "Docker is not running. Start Docker Desktop, wait until it says 'Engine running', then try again." }

    $running = @(docker compose ps --status running --services 2>&1 | ForEach-Object { "$_" })
    if (($running -notcontains "mosquitto") -and (Test-Port $mqttPort)) {
        $owner = Get-NetTCPConnection -LocalPort $mqttPort -State Listen -ErrorAction SilentlyContinue |
                 ForEach-Object { (Get-Process -Id $_.OwningProcess).ProcessName } | Select-Object -Unique
        throw "Port $mqttPort is already used by: $($owner -join ', '). Close that broker first (for example the Windows mosquitto window, or 'Stop-Service mosquitto')."
    }
    Write-Host "[stack] starting Docker services (first time downloads the images)..."
    docker compose up -d
    if ($LASTEXITCODE -ne 0) { throw "docker compose up failed. See the message above." }
}

Write-Host -NoNewline "[stack] waiting for the broker on port $mqttPort"
$ok = $false
for ($i = 0; $i -lt 30; $i++) {
    if (Test-Port $mqttPort) { $ok = $true; break }
    Write-Host -NoNewline "."
    Start-Sleep 1
}
Write-Host ""
if (-not $ok) { throw "No broker on localhost:$mqttPort after 30 s. Check: docker compose logs mosquitto" }
Write-Host "[stack] broker is up."

# ---------- Python processes ----------
$logDir = Join-Path "results\runs" $Tag
New-Item -ItemType Directory -Force $logDir -ErrorAction Stop | Out-Null
$script:procs = @()

function Start-Py([string]$Name, [string[]]$PyArgs) {
    $out = Join-Path $logDir "$Name.log"
    $err = Join-Path $logDir "$Name.err.log"
    $p = Start-Process -FilePath "python" -ArgumentList (@("-u") + $PyArgs) -NoNewWindow -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err -ErrorAction Stop
    $script:procs += [pscustomobject]@{ Name = $Name; Proc = $p; Log = $out; Err = $err }
    Write-Host "[stack] started $Name (pid $($p.Id)), log $out"
}

$machineProcs = @()
try {
    Start-Py "gateway" @("scripts\spb_gateway.py")
    if (-not $NoMonitor) { Start-Py "monitor" @("scripts\spb_monitor.py", "--only", "NBIRTH,DBIRTH,DDEATH,NDEATH") }
    Start-Sleep 3   # let the gateway connect and send NBIRTH

    foreach ($m in $Machines) {
        $name, $file = $m -split "=", 2
        if (-not (Test-Path $file)) {
            throw "Replay file $file not found. Make it with: python scripts\export_replay.py --bearing <bearing> --condition N15_M07_F10"
        }
        $simArgs = @("scripts\machine_sim.py", "--machine", $name, "--replay", $file)
        if ($Count -gt 0) { $simArgs += @("--count", "$Count") }
        Start-Py $name $simArgs
        $machineProcs += $name
    }

    Write-Host ""
    Write-Host "[stack] running. Status every 5 s. Press Ctrl+C to stop."
    Write-Host ""
    while ($true) {
        Start-Sleep 5
        foreach ($p in $script:procs) {
            if ($p.Proc.HasExited -and $p.Name -notin $machineProcs) {
                Write-Host "[stack] $($p.Name) stopped (exit $($p.Proc.ExitCode)). Last errors:"
                Get-Content $p.Err -Tail 5 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    $_" }
                throw "$($p.Name) stopped"
            }
        }
        foreach ($p in ($script:procs | Where-Object { $_.Name -in $machineProcs })) {
            $last = Get-Content $p.Log -Tail 1 -ErrorAction SilentlyContinue
            Write-Host "  $($p.Name): $last"
        }
        $gwLast = Select-String -Path (Join-Path $logDir "gateway.log") -Pattern "DDATA" -ErrorAction SilentlyContinue |
                  Select-Object -Last 1
        if ($gwLast) { Write-Host "  gateway: $($gwLast.Line)" }
        $alive = $script:procs | Where-Object { ($_.Name -in $machineProcs) -and -not $_.Proc.HasExited }
        if ($Count -gt 0 -and -not $alive) {
            Write-Host "[stack] all machines finished."
            break
        }
    }
} finally {
    Write-Host "[stack] stopping Python processes..."
    Start-Sleep 1   # give processes a moment to finish after Ctrl+C
    foreach ($p in $script:procs) {
        if (-not $p.Proc.HasExited) { Stop-Process -Id $p.Proc.Id -ErrorAction SilentlyContinue }
    }
    if ($StopDocker -and -not $NoDocker) {
        Write-Host "[stack] stopping Docker services..."
        docker compose down
    }
    Write-Host "[stack] logs are in $logDir"
    $alarms = Select-String -Path (Join-Path $logDir "gateway.log") -Pattern "\*\*\*" -ErrorAction SilentlyContinue
    if ($alarms) {
        Write-Host "[stack] status changes and model loads:"
        $alarms | ForEach-Object { Write-Host "    $($_.Line)" }
    }
}
