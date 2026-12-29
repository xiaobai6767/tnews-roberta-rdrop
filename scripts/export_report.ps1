param(
    [string]$Docx = "",
    [string]$Pdf = ""
)
$ErrorActionPreference = "Stop"
$reportDir = Join-Path $PSScriptRoot "..\report"
if (-not $Docx) {
    $Docx = (Get-ChildItem $reportDir -Filter "*.docx" |
        Where-Object { $_.Name -notmatch "模板" } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1).FullName
}
$Docx = [System.IO.Path]::GetFullPath($Docx)
if (-not $Pdf) { $Pdf = [System.IO.Path]::ChangeExtension($Docx, ".pdf") }
$Pdf = [System.IO.Path]::GetFullPath($Pdf)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false)
    $doc.Fields.Update() | Out-Null
    try { $doc.TablesOfContents(1).Update() } catch { Write-Warning "TOC update failed: $_" }
    $doc.Repaginate()
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $doc.ExportAsFixedFormat($Pdf, 17)
    Write-Output "Saved Word: $Docx"
    Write-Output "Suggested PDF: $Pdf"
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
