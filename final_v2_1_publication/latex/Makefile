# Reproducible LaTeX + BibTeX build for UARCap v2.1 Publication Package
PDFLATEX ?= pdflatex -interaction=nonstopmode
BIBTEX   ?= bibtex

.PHONY: all manuscript supplement overview clean

all: manuscript supplement overview

manuscript: UARCap_Manuscript_v2.1.pdf

UARCap_Manuscript_v2.1.pdf: UARCap_Manuscript_v2.1.tex REFERENCES_VERIFIED_v2.bib figures/*.pdf
	$(PDFLATEX) UARCap_Manuscript_v2.1.tex
	$(BIBTEX) UARCap_Manuscript_v2.1
	$(PDFLATEX) UARCap_Manuscript_v2.1.tex
	$(PDFLATEX) UARCap_Manuscript_v2.1.tex

supplement: Supplementary_Materials_v2.1.pdf

Supplementary_Materials_v2.1.pdf: Supplementary_Materials_v2.1.tex figures/*.pdf
	$(PDFLATEX) Supplementary_Materials_v2.1.tex
	$(PDFLATEX) Supplementary_Materials_v2.1.tex

overview: FIGURE_DESIGN_OVERVIEW.pdf

FIGURE_DESIGN_OVERVIEW.pdf: FIGURE_DESIGN_OVERVIEW.tex figures/*.pdf
	$(PDFLATEX) FIGURE_DESIGN_OVERVIEW.tex
	$(PDFLATEX) FIGURE_DESIGN_OVERVIEW.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk
