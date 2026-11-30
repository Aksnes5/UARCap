# UARCap Q2 V3 handoff: Windows PowerShell download/reassembly helper.
# Run from a NEW directory. Does not overwrite an existing worktree.
$ErrorActionPreference = "Stop"
$Repo = "https://github.com/Aksnes5/UARCap.git"
$Branch = "antigravity/uarcap-q2-final-paper-handoff"
$Dir = "UARCap_handoff"

if (Test-Path $Dir) { throw "Refusing to overwrite existing $Dir" }
git clone --branch $Branch $Repo $Dir
Set-Location $Dir

function Join-Parts($pattern, $out) {
  $files = Get-ChildItem $pattern | Sort-Object Name
  if (-not $files) { throw "No parts for $pattern" }
  $fs = [IO.File]::Create($out)
  try {
    foreach ($f in $files) {
      $in = [IO.File]::OpenRead($f.FullName)
      try { $in.CopyTo($fs) } finally { $in.Close() }
    }
  } finally { $fs.Close() }
}

Join-Parts "paper_handoff\17_INTEGRITY_MANIFESTS\assets_parts\UARCAP_RESEARCH_ASSETS_20261130.tar.gz.part-*" "assets.tar.gz"
Join-Parts "paper_handoff\01_RAW_CONVERSATIONS\raw_public.tar.gz.part-*" "raw_public.tar.gz"

tar -xzf assets.tar.gz
tar -xzf raw_public.tar.gz
tar -xzf paper_handoff\01_RAW_CONVERSATIONS\c357_redacted.tar.gz

Write-Host "Extracted. Read paper_handoff/00_START_HERE/LAPTOP_START_HERE.md"
Write-Host "Full raw c357 is encrypted at paper_handoff/01_RAW_CONVERSATIONS/c357_full.tar.gz.enc; key is not in the repository."
