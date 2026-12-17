function wait-for-report($path) {
    for($i=0;$i -lt 300 -and !(Test-Path $path);$i++){Start-Sleep -Seconds 2}
    if(!(Test-Path $path)){throw "Missing post-export report: $path"}
}
