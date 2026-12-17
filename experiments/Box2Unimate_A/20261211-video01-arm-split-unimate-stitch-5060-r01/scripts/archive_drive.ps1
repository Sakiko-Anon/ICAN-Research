param([Parameter(Mandatory)][string]$RunDirectory)
$ErrorActionPreference='Stop'
$folder=(Get-Content "$RunDirectory/cache/cloud_folder.json" -Raw | ConvertFrom-Json).data
$receipts=@()
$previous="$RunDirectory/cache/drive_receipts.json"
if (Test-Path -LiteralPath $previous) {
  $receipts=@(Get-Content $previous -Raw | ConvertFrom-Json)
}
$files = @(Get-ChildItem -LiteralPath "$RunDirectory/outputs" -File | Where-Object { $_.Extension -in '.mp4','.zip' } | Sort-Object Length)
foreach ($f in $files) {
    if ($f.Name -in $receipts.name) {continue}
    $path="outputs/$($f.Name)"
    $receipt=lark-cli drive +upload --file "./$RunDirectory/$path" --folder-token $folder.folder_token --name $f.Name --as user |
        ConvertFrom-Json
    if ($LASTEXITCODE -or -not $receipt.ok -or -not $receipt.data.file_token) {throw "Upload failed for $($f.Name)"}
    $url=$receipt.data.url
    if (-not $url) {$url = "https://gcntfe9jqoe9.feishu.cn/file/$($receipt.data.file_token)"}
    $receipts+=@{name=$f.Name; local_path=$path; url=$url; token=$receipt.data.file_token
                 size_bytes=$f.Length; sha256=(Get-FileHash -LiteralPath $f.FullName).Hash.ToLowerInvariant()}
    $receipts | ConvertTo-Json -AsArray -Depth 5 | Set-Content -Encoding utf8NoBOM $previous
    "$($f.Name) $url"
}
$listing=lark-cli drive files list --folder-token $folder.folder_token --page-all --as user | ConvertFrom-Json
if (-not $listing.ok -or $receipts.Count -ne $files.Count -or @($receipts | Where-Object {$_.token -notin $listing.data.files.token}).Count) {
    throw 'Drive verification failed'
}
@{folder_url=$folder.url; files=$receipts} | ConvertTo-Json -Depth 5 |
    Set-Content -Encoding utf8NoBOM "$RunDirectory/cache/drive_index.json"
