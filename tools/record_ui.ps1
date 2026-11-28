# Record the web page of the camera as the tutorial's animations: a headless Chrome (its own profile) is driven over the
# DevTools protocol, taps are shown with a blue circle, and every picture is saved with how long it should stay.
# Windows + Google Chrome. The app has to be running first (simulation is enough, with the access code off), e.g. in WSL:
#
#     python3 -m catcam --backend fake      # config.json: "port": 18080, "auth": {"enabled": false}, "fake": {"speed": 0.3}
#
#     .\tools\record_ui.ps1 -Scenario live  -OutDir $env:TEMP\live  -Port 18080
#     .\tools\record_ui.ps1 -Scenario zone  -OutDir $env:TEMP\zone  -Port 18080     # saves a new zone: restart the app after
#     python3 tools/make_tutorial_gifs.py --assemble <OutDir> docs/tutorial/images/live.gif
#
# Only ASCII in this file (Windows PowerShell 5.1 reads it in the system code page): Chinese text is written as \uXXXX.
param(
    [Parameter(Mandatory = $true)][ValidateSet('live', 'zone')][string]$Scenario,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [int]$Port = 18080,
    [int]$DebugPort = 9333,
    [string]$Chrome = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
)
$ErrorActionPreference = 'Stop'
$base = "http://localhost:$Port"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Get-ChildItem -LiteralPath $OutDir -Filter *.png | Remove-Item -Force
$profileDir = Join-Path ([IO.Path]::GetTempPath()) "catcam-record-$DebugPort"
$proc = Start-Process -FilePath $Chrome -PassThru -WindowStyle Hidden -ArgumentList @(
    '--headless=new', '--disable-gpu', '--hide-scrollbars', '--no-first-run', "--user-data-dir=$profileDir",
    "--remote-debugging-port=$DebugPort", 'about:blank')
$durations = New-Object System.Collections.Generic.List[int]
try {
    $page = $null
    for ($i = 0; $i -lt 50 -and -not $page; $i++) {
        Start-Sleep -Milliseconds 200
        # the parentheses make Windows PowerShell unroll the JSON array before it is filtered
        try { $page = (Invoke-RestMethod "http://127.0.0.1:$DebugPort/json/list") | Where-Object { $_.type -eq 'page' } | Select-Object -First 1 } catch { }
    }
    if (-not $page) { throw 'Chrome did not open its DevTools port' }
    $ws = New-Object System.Net.WebSockets.ClientWebSocket
    $none = [Threading.CancellationToken]::None
    $ws.ConnectAsync([Uri]$page.webSocketDebuggerUrl, $none).GetAwaiter().GetResult() | Out-Null
    $script:id = 0

    function Receive-Message {
        $buffer = New-Object byte[] 65536
        $segment = New-Object System.ArraySegment[byte] -ArgumentList (, $buffer)
        $stream = New-Object System.IO.MemoryStream
        do {
            $result = $ws.ReceiveAsync($segment, $none).GetAwaiter().GetResult()
            $stream.Write($buffer, 0, $result.Count)
        } while (-not $result.EndOfMessage)
        [Text.Encoding]::UTF8.GetString($stream.ToArray())
    }
    function Send-Cdp([string]$method, $params = @{}) {
        $script:id++
        $bytes = [Text.Encoding]::UTF8.GetBytes((@{ id = $script:id; method = $method; params = $params } | ConvertTo-Json -Compress -Depth 6))
        $ws.SendAsync((New-Object System.ArraySegment[byte] -ArgumentList (, $bytes)), 'Text', $true, $none).GetAwaiter().GetResult() | Out-Null
        while ($true) {
            $text = Receive-Message
            if ($text -match ('"id":' + $script:id + '[,}]')) { return $text }
        }
    }
    function Invoke-Js([string]$expression) {
        ((Send-Cdp 'Runtime.evaluate' @{ expression = $expression; returnByValue = $true; awaitPromise = $true }) | ConvertFrom-Json).result.result.value
    }
    function Save-Frame([int]$ms) {
        $reply = Send-Cdp 'Page.captureScreenshot' @{ format = 'png' }
        $data = [regex]::Match($reply, '"data":"([A-Za-z0-9+/=]+)"').Groups[1].Value
        [IO.File]::WriteAllBytes((Join-Path $OutDir ('{0:d4}.png' -f $durations.Count)), [Convert]::FromBase64String($data))
        $durations.Add($ms)
    }
    function Watch([double]$seconds, [int]$every = 125) {
        # pictures at (about) this pace; each one stays as long as it took to get the next, so that time runs true
        $clock = [Diagnostics.Stopwatch]::StartNew()
        while ($clock.Elapsed.TotalSeconds -lt $seconds) {
            $start = $clock.ElapsedMilliseconds
            Save-Frame $every
            $spent = $clock.ElapsedMilliseconds - $start
            if ($spent -lt $every) { Start-Sleep -Milliseconds ($every - $spent) }
            $durations[$durations.Count - 1] = [int]($clock.ElapsedMilliseconds - $start)
        }
    }
    function Tap($point, [int]$hold = 600) {
        $x = [double]$point[0]; $y = [double]$point[1]
        Invoke-Js ("(function(x,y){var d=document.createElement('div');d.id='__tap';d.style.cssText='position:fixed;left:'+(x-17)+'px;top:'+(y-17)+" +
            "'px;width:34px;height:34px;border-radius:50%;background:rgba(0,110,255,.30);border:2px solid rgba(0,110,255,.95);z-index:99999;pointer-events:none';" +
            "document.body.appendChild(d);setTimeout(function(){d.remove()},650);})($x,$y)") | Out-Null
        Save-Frame 350
        Send-Cdp 'Input.dispatchMouseEvent' @{ type = 'mousePressed'; x = $x; y = $y; button = 'left'; clickCount = 1 } | Out-Null
        Send-Cdp 'Input.dispatchMouseEvent' @{ type = 'mouseReleased'; x = $x; y = $y; button = 'left'; clickCount = 1 } | Out-Null
        Start-Sleep -Milliseconds 700      # let the tap circle go and the page catch up
        Save-Frame $hold
    }
    function Find-Center([string]$js) {
        # in the middle of the screen: the tab bar at the bottom would take a tap meant for something under it
        $r = Invoke-Js ("(function(){var e=$js; if(!e) return null; var b=e.getBoundingClientRect();" +
            "if(b.bottom>innerHeight-90||b.top<40){e.scrollIntoView({block:'center'}); b=e.getBoundingClientRect();} return [b.x+b.width/2, b.y+b.height/2];})()")
        if (-not $r) { throw "not on the page: $js" }
        $r
    }
    function Button([string]$escapedText) {
        Find-Center "[].slice.call(document.querySelectorAll('button')).filter(function(b){return b.textContent.indexOf('$escapedText')>=0})[0]"
    }
    function Wait-Picture {
        for ($i = 0; $i -lt 60; $i++) {
            if (Invoke-Js "[].slice.call(document.images).some(function(i){return i.naturalWidth>100})") { return }
            Start-Sleep -Milliseconds 250
        }
        throw 'the camera picture never appeared'
    }

    Send-Cdp 'Page.enable' | Out-Null
    Send-Cdp 'Emulation.setDeviceMetricsOverride' @{ width = 390; height = 760; deviceScaleFactor = 2; mobile = $true } | Out-Null

    if ($Scenario -eq 'live') {
        Send-Cdp 'Page.navigate' @{ url = "$base/#/live" } | Out-Null
        Start-Sleep -Seconds 2
        Wait-Picture
        Start-Sleep -Seconds 2
        Watch 10.0 125
    }
    else {
        Send-Cdp 'Page.navigate' @{ url = "$base/#/zones" } | Out-Null
        Start-Sleep -Seconds 2
        Wait-Picture
        Start-Sleep -Seconds 1
        Save-Frame 1200
        Tap (Button '\u65b0\u533a\u57df')                                    # the button "+ new zone"
        $box = Invoke-Js "(function(){var b=document.querySelector('.stage svg').getBoundingClientRect(); return [b.x,b.y,b.width,b.height];})()"
        foreach ($corner in @(@(0.30, 0.66), @(0.55, 0.66), @(0.58, 0.95), @(0.27, 0.95))) {
            Tap @(($box[0] + $corner[0] * $box[2]), ($box[1] + $corner[1] * $box[3])) 500
        }
        Tap (Button '\u5b8c\u6210') 1500                                     # "done": the polygon is closed
        Start-Sleep -Seconds 3                                               # the hint on top of the list goes away by itself
        Save-Frame 300
        Tap (Find-Center "[].slice.call(document.querySelectorAll('input')).pop()") 300
        foreach ($text in @('', '\u8fc7', '\u8fc7\u9053')) {                  # type the name of the new zone
            Invoke-Js "(function(){var i=[].slice.call(document.querySelectorAll('input')).pop(); i.value='$text'; i.dispatchEvent(new Event('input',{bubbles:true}));})()" | Out-Null
            Save-Frame 450
        }
        Save-Frame 800
        Tap (Button '\u4fdd\u5b58\u533a\u57df') 2000                         # "save the zones"
        $names = (Invoke-RestMethod "$base/api/state").zones -join ' '
        if ($names -notmatch ([string][char]0x8FC7 + [string][char]0x9053)) { throw "the zone was not saved (zones: $names)" }
        Invoke-Js "window.scrollTo(0,0)" | Out-Null
        Tap (Find-Center "document.querySelector('#tabs a[data-tab=live]')") 300
        Wait-Picture
        # one whole walk of the simulated cat (about 9 s at speed 0.3): it goes through the new zone once
        Watch 9.5 150
    }
    $durations | Set-Content -LiteralPath (Join-Path $OutDir 'durations.txt') -Encoding ascii
    "$($durations.Count) pictures in $OutDir"
}
finally {
    if ($ws) { $ws.Dispose() }
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
}
