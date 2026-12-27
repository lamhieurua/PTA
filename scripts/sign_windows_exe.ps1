<#
.SYNOPSIS
    Ký số Windows Authenticode (Code Signing) cho PTA_FlowRegime_Studio.exe và Setup.exe
    với chứng thư tự ký CN=BabyLeeSiniuchi (lưu tại Cert:\CurrentUser\My).
.NOTES
    Chạy bằng PowerShell khi cần đóng dấu Authenticode cho các tệp .exe Windows.
    Chứng thư tự ký giúp xác nhận tính toàn vẹn tệp thực thi của BabyLeeSiniuchi trên Windows;
    để tránh cảnh báo SmartScreen trên máy người dùng bên ngoài cần cài đặt tệp .cer vào Trusted Root
    hoặc mua chứng thư CA công cộng.
#>
param(
    [string[]]$Targets = @("PTA_FlowRegime_Studio.exe", "Setup.exe"),
    [string]$Subject = "CN=BabyLeeSiniuchi, O=BabyLeeSiniuchi, OU=PTA FlowRegime Studio"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$CertOut = Join-Path $ProjectRoot "BabyLeeSiniuchi_CodeSigning.cer"

$cert = Get-ChildItem -Path Cert:\CurrentUser\My -CodeSigningCert |
    Where-Object { $_.Subject -like "*CN=BabyLeeSiniuchi*" } |
    Sort-Object NotAfter -Descending |
    Select-Object -First 1

if (-not $cert) {
    Write-Host "[1/3] Dang tao chung thu Code Signing tu ky cho BabyLeeSiniuchi..."
    $cert = New-SelfSignedCertificate `
        -Type CodeSigningCert `
        -Subject $Subject `
        -KeyAlgorithm RSA `
        -KeyLength 3072 `
        -HashAlgorithm SHA256 `
        -NotAfter (Get-Date).AddYears(5) `
        -CertStoreLocation "Cert:\CurrentUser\My"
}

Write-Host "[2/3] Xuat chung thu cong khai (.cer): $CertOut"
Export-Certificate -Cert $cert -FilePath $CertOut -Force | Out-Null

Write-Host "[3/3] Dang ky Authenticode cho cac tep .exe..."
foreach ($rel in $Targets) {
    $full = Join-Path $ProjectRoot $rel
    if (Test-Path $full) {
        $sig = Set-AuthenticodeSignature -FilePath $full -Certificate $cert -HashAlgorithm SHA256
        Write-Host ("  -> {0} | Status={1} | Thumbprint={2}" -f $rel, $sig.Status, $cert.Thumbprint)
    } else {
        Write-Host ("  -> [SKIP] Khong tim thay: {0}" -f $rel)
    }
}
