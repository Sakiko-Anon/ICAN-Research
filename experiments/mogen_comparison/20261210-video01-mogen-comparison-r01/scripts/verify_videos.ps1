$ErrorActionPreference='Stop'
$D=Join-Path (Split-Path $PSScriptRoot) 'comparison/videos'
$Rows=@()
foreach($name in @('DancingBox','dense_42','sparse_42','linear_fixed_ik','overview')){
 $a=Join-Path $D "mesh_$name.mp4"; $b=Join-Path $D "$name.mp4"
 if(-not (Test-Path $a)){ continue }
 ffmpeg -hide_banner -loglevel error -nostdin -y -i $a -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p -movflags '+faststart' $b
 if($LASTEXITCODE -ne 0){throw "ffmpeg failed $name"}
 $m=ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration -of json $b | ConvertFrom-Json
 $k=$m.streams[0]
 if($k.nb_read_frames -ne 371 -or $k.r_frame_rate -ne '30/1' -or $k.codec_name -ne 'h264'){throw "Invalid video $name"}
 $Rows+=[pscustomobject]@{file="$name.mp4";codec=$k.codec_name;size="$($k.width)x$($k.height)";fps=$k.r_frame_rate;frames=$k.nb_read_frames;duration=$k.duration}
}
$Rows | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 (Join-Path (Split-Path $PSScriptRoot) 'audit/video_readback.json')
$Rows | Format-Table

