param(
    [ValidateSet("All", "Core", "Full")]
    [string]$Mode = "All",
    [string]$SrcDir = "E:\project\git\dist",
    [string]$CoreFile = "PTA_FlowRegime_Studio_Core_Portable_v4.2.zip",
    [string]$FullFile = "PTA_FlowRegime_Studio_Offline_Installer.zip",
    [string]$Remote = "project",
    [string]$BaseFolder = "PTA_Public_Releases"
)

if (-not (Get-Command rclone -ErrorAction SilentlyContinue)) {
    Write-Error "Chua cai rclone hoac chua them vao PATH."
    exit 1
}

$jobs = @()
if ($Mode -eq "All" -or $Mode -eq "Core") {
    $jobs += [pscustomobject]@{
        Name = "Core Portable"
        File = $CoreFile
        Sub  = "Core_Portable"
    }
}
if ($Mode -eq "All" -or $Mode -eq "Full") {
    $jobs += [pscustomobject]@{
        Name = "Offline Installer (Gemma 4)"
        File = $FullFile
        Sub  = "Offline_Installer"
    }
}

foreach ($j in $jobs) {
    $localPath = Join-Path $SrcDir $j.File
    if (-not (Test-Path -LiteralPath $localPath -PathType Leaf)) {
        Write-Error "Khong tim thay file: $localPath"
        exit 1
    }

    $remoteFolder = "${Remote}:$BaseFolder/$($j.Sub)"
    $remoteFile   = "$remoteFolder/$($j.File)"

    Write-Host "`n=== Uploading $($j.Name) -> $remoteFolder ===" -ForegroundColor Cyan
    rclone copyto $localPath $remoteFile --drive-chunk-size 64M --retries 5 --progress
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Upload that bai ($($j.File)). Chay lai lenh de tiep tuc."
        exit 1
    }

    $fileLink = (rclone link $remoteFile | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { $fileLink = "(chua lay duoc link - kiem tra quyen tren web Drive)" }

    $folderLink = (rclone link $remoteFolder | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { $folderLink = "(chua lay duoc link - kiem tra quyen tren web Drive)" }

    $hash = (Get-FileHash -LiteralPath $localPath -Algorithm SHA256).Hash

    Write-Host "FILE:        $($j.File)" -ForegroundColor Green
    Write-Host "FILE_LINK:   $fileLink" -ForegroundColor Green
    Write-Host "FOLDER_LINK: $folderLink" -ForegroundColor Yellow
    Write-Host "SHA256:      $hash" -ForegroundColor Yellow
}