param(
    [string]$TexBin = "",
    [switch]$SkipFigures,
    [switch]$SkipCompanions,
    [switch]$RunAudit
)

# UARCap v2.3.1 B+ Non-Recomputing Build Script
# Strictly obeys Codex B+ Proposal §6 & §8:
# - NEVER executes recompute_n4_gen_letter_cgm.py or alters frozen evidence/receipts.
# - Compiles Main, Supplement, and Figure Design Overview from authoritative LaTeX + BibTeX.
# - Exports synchronized Markdown & Word DOCX (with Abstract + OOXML-compliant OMML equations).
# - Optionally runs non-recomputing 137-field provenance + live-artist + 4-format sync audit.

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

if (-not $SkipFigures) {
    Write-Host "[1/5] Generating v2.3.1 B+ vector figures from frozen read-only evidence..."
    python (Join-Path $RootDir "scripts\generate_publication_figures.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "generate_publication_figures.py failed" }
}

Push-Location $LatexDir
try {
    Write-Host "[2/5] Compiling Main Manuscript (UARCap_Manuscript_v2.3.1_BPLUS.tex -> .bbl -> PDF)..."
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.3.1_BPLUS.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Main" }
    bibtex UARCap_Manuscript_v2.3.1_BPLUS | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed on Main" }
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.3.1_BPLUS.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Main" }
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.3.1_BPLUS.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed on Main" }
    Copy-Item -Force "UARCap_Manuscript_v2.3.1_BPLUS.pdf" (Join-Path $RootDir "UARCap_Manuscript_v2.3.1_BPLUS_Publication.pdf")

    Write-Host "[3/5] Compiling Supplementary Materials (Supplementary_Materials_v2.3.1_BPLUS.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v2.3.1_BPLUS.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Supplement" }
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v2.3.1_BPLUS.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Supplement" }
    Copy-Item -Force "Supplementary_Materials_v2.3.1_BPLUS.pdf" (Join-Path $RootDir "Supplementary_Materials_v2.3.1_BPLUS.pdf")

    Write-Host "[4/5] Compiling Figure Design Overview (FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Overview" }
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Overview" }
    Copy-Item -Force "FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.pdf" (Join-Path $RootDir "FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.pdf")

    Write-Host "ALL THREE v2.3.1 B+ PDFs COMPILED SUCCESSFULLY (zero statistical recomputation)."
} finally {
    Pop-Location
}

if (-not $SkipCompanions) {
    Write-Host "[5/5] Exporting synchronized Markdown & Word DOCX (Abstract + OOXML-compliant OMML)..."
    python (Join-Path $RootDir "scripts\export_v2_3_1_bplus_companions.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "export_v2_3_1_bplus_companions.py failed" }
}

if ($RunAudit) {
    Write-Host "[AUDIT] Running non-recomputing v2.3.1 B+ 137-field provenance + live-artist + 4-format audit..."
    python (Join-Path $RootDir "scripts\audit_v2_3_1_bplus.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "audit_v2_3_1_bplus.py failed" }
}
