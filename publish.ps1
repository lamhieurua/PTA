param(
    [string]$Message = "",
    [string]$Version = "",
    [string]$DriveFile = "",
    [string]$GitRemote = "project",
    [string]$DriveRemote = "project",
    [string]$DriveFolder = "PTA_Public_Releases",
    [switch]$DriveOnly
)

# 1. Tuy chon: upload file nang len folder con Drive va doi sang link tai thang
if ($DriveFile -ne "") {
    if (-not (Test-Path -LiteralPath $DriveFile -PathType Leaf)) {
        Write-Error "Khong tim thay file: $DriveFile"
        exit 1
    }
    if (-not (Get-Command rclone -ErrorAction SilentlyContinue)) {
        Write-Error "Chua cai rclone hoac chua them vao PATH."
        exit 1
    }

    $fileName = Split-Path -Path $DriveFile -Leaf
    rclone copy $DriveFile "${DriveRemote}:$DriveFolder/"
    if ($LASTEXITCODE -ne 0) { Write-Error "Upload Drive that bai."; exit 1 }

    $rawLink = (rclone link "${DriveRemote}:$DriveFolder/$fileName" | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $rawLink) {
        Write-Error "Khong lay duoc link chia se tu Google Drive."
        exit 1
    }

    if ($rawLink -match '(?:/d/|id=)([a-zA-Z0-9_-]+)') {
        $directLink = "https://drive.google.com/uc?export=download&id=$($Matches[1])"
        Write-Host "DIRECT_LINK=$directLink" -ForegroundColor Green
    } else {
        Write-Host "RAW_LINK=$rawLink" -ForegroundColor Yellow
    }

    if ($DriveOnly) { exit 0 }
}

if ($Message -eq "") {
    Write-Error "Can truyen -Message khi commit/push len GitHub."
    exit 1
}

# 2. Kiem tra nhanh hien tai va chan file nang/nhay cam truoc khi commit
$branchRaw = git branch --show-current
if ($LASTEXITCODE -ne 0 -or -not $branchRaw) {
    Write-Error "Khong xac dinh duoc nhanh git hien tai."
    exit 1
}
$branch = $branchRaw.Trim()

git add -A
$stagedFiles = git -c core.quotepath=false diff --cached --name-only
if ($stagedFiles) {
    foreach ($f in $stagedFiles) {
        if ($f -match '(^|[/\\])(\.env$|rclone\.conf$|credentials\.json$|token\.json$)') {
            git reset HEAD -- | Out-Null
            Write-Error "Phat hien file nhay cam '$f' bi dua vao commit. Hay them vao .gitignore."
            exit 1
        }
        if (Test-Path -LiteralPath $f -PathType Leaf) {
            $sizeMB = (Get-Item -LiteralPath $f).Length / 1MB
            if ($sizeMB -gt 95) {
                git reset HEAD -- | Out-Null
                Write-Error "File '$f' nang $([math]::Round($sizeMB,1)) MB (lon hon 95 MB). Hay dua vao .gitignore hoac upload qua -DriveFile."
                exit 1
            }
        }
    }

    git commit -m $Message
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

git push -u $GitRemote $branch
if ($LASTEXITCODE -ne 0) { exit 1 }

# 3. Neu co -Version (vi du v0.1, v1.2), tao va day tag de GitHub Actions tu dong goi Release
if ($Version -ne "") {
    $existingTag = git tag -l $Version
    if ($existingTag) {
        Write-Error "Tag '$Version' da ton tai. Hay chon so phien ban moi."
        exit 1
    }
    git tag $Version
    if ($LASTEXITCODE -ne 0) { exit 1 }
    git push $GitRemote $Version
    if ($LASTEXITCODE -ne 0) { exit 1 }
}