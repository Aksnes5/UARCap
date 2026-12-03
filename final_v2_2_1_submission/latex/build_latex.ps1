param(
    [string]$TexBin = "",
    [switch]$SkipReceipt,
    [switch]$SkipFigures,
    [switch]$SkipDocx,
    [switch]$RunAudit
)

$ErrorActionPreference = "Stop"
$LatexDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir  = Split-Path -Parent $LatexDir

if ($TexBin -ne "" -and (Test-Path $TexBin)) {
    $env:PATH = "$TexBin;$env:PATH"
} elseif (-not (Get-Command pdflatex -ErrorAction SilentlyContinue)) {
    $SiblingTinyTex = Join-Path (Split-Path -Parent $RootDir) "UARCap_V2_1_Publication\tools\TinyTeX\bin\windows"
    if (Test-Path $SiblingTinyTex) {
        $env:PATH = "$SiblingTinyTex;$env:PATH"
    }
}

if (-not $SkipReceipt) {
    Write-Host "[1/6] Recomputing N4 GEN_LETTER 2-way CGM receipt from bundled raw slice..."
    python (Join-Path $RootDir "scripts\recompute_n4_gen_letter_cgm.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "recompute_n4_gen_letter_cgm.py failed" }
}

if (-not $SkipFigures) {
    Write-Host "[2/6] Generating provenance-backed v2.2.1 figures..."
    python (Join-Path $RootDir "scripts\generate_publication_figures.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "generate_publication_figures.py failed" }
}

Push-Location $LatexDir
try {
    Write-Host "[3/6] Compiling Main Manuscript (UARCap_Manuscript_v2.2.1.tex -> .bbl -> PDF)..."
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.2.1.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Main" }
    bibtex UARCap_Manuscript_v2.2.1 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed on Main" }
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.2.1.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Main" }
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.2.1.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed on Main" }
    Copy-Item -Force "UARCap_Manuscript_v2.2.1.pdf" (Join-Path $RootDir "UARCap_Manuscript_v2.2.1_Publication.pdf")

    Write-Host "[4/6] Compiling Supplementary Materials (Supplementary_Materials_v2.2.1.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v2.2.1.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Supplement" }
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v2.2.1.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Supplement" }
    Copy-Item -Force "Supplementary_Materials_v2.2.1.pdf" (Join-Path $RootDir "Supplementary_Materials_v2.2.1.pdf")

    Write-Host "[5/6] Compiling Figure Design Overview (FIGURE_DESIGN_OVERVIEW_v2.2.1.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v2.2.1.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Overview" }
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v2.2.1.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Overview" }
    Copy-Item -Force "FIGURE_DESIGN_OVERVIEW_v2.2.1.pdf" (Join-Path $RootDir "FIGURE_DESIGN_OVERVIEW_v2.2.1.pdf")

    Write-Host "ALL THREE v2.2.1 PDFs COMPILED SUCCESSFULLY."
} finally {
    Pop-Location
}

if (-not $SkipDocx) {
    Write-Host "[6/6] Building synced Markdown & DOCX from compiled LaTeX + .bbl..."
    python (Join-Path $RootDir "scripts\build_v2_2_1_docx.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "build_v2_2_1_docx.py failed" }
}

if ($RunAudit) {
    Write-Host "[AUDIT] Running full v2.2.1 provenance + live-artist + PDF semantic audit..."
    python (Join-Path $RootDir "scripts\audit_figures_semantic.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "audit_figures_semantic.py failed" }
}
