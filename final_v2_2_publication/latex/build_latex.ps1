param(
    [string]$TexBin = "",
    [switch]$SkipFigures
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

if (-not $SkipFigures) {
    Write-Host "[1/4] Generating provenance-backed v2.2 figures..."
    python (Join-Path $RootDir "scripts\generate_publication_figures.py") --root $RootDir
}

Push-Location $LatexDir
try {
    Write-Host "[2/4] Compiling Main Manuscript (UARCap_Manuscript_v2.2.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.2.tex | Out-Null
    bibtex UARCap_Manuscript_v2.2 | Out-Null
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.2.tex | Out-Null
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v2.2.tex | Out-Null
    Copy-Item -Force "UARCap_Manuscript_v2.2.pdf" (Join-Path $RootDir "UARCap_Manuscript_v2.2_Publication.pdf")

    Write-Host "[3/4] Compiling Supplementary Materials (Supplementary_Materials_v2.2.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v2.2.tex | Out-Null
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v2.2.tex | Out-Null
    Copy-Item -Force "Supplementary_Materials_v2.2.pdf" (Join-Path $RootDir "Supplementary_Materials_v2.2.pdf")

    Write-Host "[4/4] Compiling Figure Design Overview (FIGURE_DESIGN_OVERVIEW_v2.2.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v2.2.tex | Out-Null
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v2.2.tex | Out-Null
    Copy-Item -Force "FIGURE_DESIGN_OVERVIEW_v2.2.pdf" (Join-Path $RootDir "FIGURE_DESIGN_OVERVIEW_v2.2.pdf")

    Write-Host "ALL THREE v2.2 PDFs COMPILED SUCCESSFULLY."
} finally {
    Pop-Location
}
