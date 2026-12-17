
param([string[]]$Groups = @('dense_42','dense_43','sparse_42','sparse_43'))
$ErrorActionPreference = 'Stop'
$run = Split-Path $PSScriptRoot -Parent
$ffmpeg = (Get-Command ffmpeg.exe).Source
$ffprobe = (Get-Command ffprobe.exe).Source
$styles = [ordered]@{ hard_vs_blend = @(371,'30/1',640)
    hard_vs_conditioned = @(371,'30/1',640)
    four_way = @(371,'30/1',1280)
    seven_seams_slow = @(182,'10/1',1280) }
$results = [ordered]@{}
foreach ($group in $Groups) {
    foreach ($style in $styles.Keys) {
        $name = $group + '_' + $style
        $source = Join-Path $run "cache/$($name)_mp4v.mp4"
        $final = Join-Path $run "comparison/videos/$name.mp4"
        if (-not (Test-Path -LiteralPath $final)) {
            & $ffmpeg -hide_banner -loglevel error -n -i $source -an -c:v libx264 -threads 2 -preset fast -crf 18 -pix_fmt yuv420p -movflags +faststart $final
            if ($LASTEXITCODE -ne 0) { throw "FFmpeg failed $name" }
        }
        $data = & $ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,pix_fmt,nb_read_frames,r_frame_rate,width,height,duration -of json $final | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0) { throw "FFprobe failed $name" }
        $v = $data.streams[0]
        $want = $styles[$style]
        if ([int]$v.nb_read_frames -ne $want[0] -or $v.r_frame_rate -ne $want[1] -or $v.width -ne $want[2] -or $v.height -ne 360 -or $v.codec_name -ne 'h264' -or $v.pix_fmt -ne 'yuv420p') {
            throw "Video readback differs for $name"
        }
        $results[$name] = $v
        Write-Output "$name $($v.nb_read_frames) frames $($v.r_frame_rate) $($v.codec_name)"
    }
}
$results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $run 'audit/video_readback.json') -Encoding utf8

