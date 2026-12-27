$repoDir = "E:\project\git"
Set-Location -LiteralPath $repoDir

$rclone = "rclone"
if (-not (Get-Command rclone -ErrorAction SilentlyContinue)) {
    $rclone = "C:\Users\hieur\AppData\Local\Microsoft\WinGet\Packages\Rclone.Rclone_Microsoft.Winget.Source_8wekyb3d8bbwe\rclone-v1.76.1-windows-amd64\rclone.exe"
}

$tags = git tag -l

$results = foreach ($sub in @("Core_Portable", "Offline_Installer")) {
    # Remote "project:" da khoa root_folder_id vao PTA_Public_Releases
    $remotePath = "project:$sub"
    $rawJson = & $rclone lsjson --files-only $remotePath
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Khong quet duoc $remotePath"
        continue
    }

    $jsonText = ($rawJson | Out-String).Trim()
    if (-not $jsonText -or $jsonText -eq "[]") { continue }

    $parsed = $jsonText | ConvertFrom-Json
    $files = if ($parsed -is [System.Array]) { $parsed } elseif ($null -ne $parsed) { @($parsed) } else { @() }

    foreach ($f in ($files | Sort-Object ModTime -Descending)) {
        if ($f -and $f.Name -like "*.zip") {
            $link = (& $rclone link "$remotePath/$($f.Name)" | Out-String).Trim()
            if ($LASTEXITCODE -ne 0 -or -not $link) {
                $link = "(LOI lay link - kiem tra quyen chia se tren web Drive)"
            }
            $sizeGB = $f.Size / 1GB
            $sizeText = if ($sizeGB -ge 1) {
                "{0:N2} GB" -f $sizeGB
            } else {
                "{0:N1} MB" -f ($f.Size / 1MB)
            }
            [pscustomobject]@{
                Folder = $sub
                Name   = $f.Name
                Size   = $sizeText
                Link   = $link
            }
        }
    }
}

$driveBlock = if ($results) {
    ($results | Format-List | Out-String).Trim()
} else {
    "(khong tim thay file .zip nao)"
}

$output = @(
    "=== GIT TAGS ==="
    ($tags -join ", ")
    ""
    "=== DRIVE FILES ==="
    $driveBlock
) -join "`r`n"

$output
$output | Set-Clipboard
Write-Host "`nDa copy ket qua vao clipboard (nhan Ctrl+V de dan cho Antigravity)." -ForegroundColor Green