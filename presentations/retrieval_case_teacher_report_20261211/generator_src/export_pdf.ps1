$ErrorActionPreference = "Stop"
$dir = "D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211\delivery"
$pptx = Get-ChildItem -Path $dir -Filter "*.pptx" | Select-Object -First 1
if (-not $pptx) {
    throw "No .pptx found in $dir"
}
$pdfPath = [System.IO.Path]::ChangeExtension($pptx.FullName, ".pdf")
Write-Host "Exporting:" $pptx.FullName
Write-Host "To PDF:   " $pdfPath

$ppt = New-Object -ComObject PowerPoint.Application
try {
    # Open(FileName, ReadOnly, Untitled, WithWindow)
    $pres = $ppt.Presentations.Open($pptx.FullName, $true, $false, $false)
    # 32 = ppSaveAsPDF
    $pres.SaveAs($pdfPath, 32)
    $pres.Close()
    Write-Host "PDF_EXPORT_SUCCESS"
} finally {
    $ppt.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) | Out-Null
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
