# Portable Makefile for UARCap v2.2 LaTeX Publication Project
PDFLATEX ?= pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX   ?= bibtex
PYTHON   ?= python

.PHONY: all figures main supp overview audit clean

all: figures main supp overview

figures:
	$(PYTHON) ../scripts/generate_publication_figures.py --root ..

main: UARCap_Manuscript_v2.2.tex REFERENCES_VERIFIED_v2.bib
	$(PDFLATEX) UARCap_Manuscript_v2.2.tex
	$(BIBTEX) UARCap_Manuscript_v2.2
	$(PDFLATEX) UARCap_Manuscript_v2.2.tex
	$(PDFLATEX) UARCap_Manuscript_v2.2.tex
	cp UARCap_Manuscript_v2.2.pdf ../UARCap_Manuscript_v2.2_Publication.pdf

supp: Supplementary_Materials_v2.2.tex
	$(PDFLATEX) Supplementary_Materials_v2.2.tex
	$(PDFLATEX) Supplementary_Materials_v2.2.tex
	cp Supplementary_Materials_v2.2.pdf ../Supplementary_Materials_v2.2.pdf

overview: FIGURE_DESIGN_OVERVIEW_v2.2.tex
	$(PDFLATEX) FIGURE_DESIGN_OVERVIEW_v2.2.tex
	$(PDFLATEX) FIGURE_DESIGN_OVERVIEW_v2.2.tex
	cp FIGURE_DESIGN_OVERVIEW_v2.2.pdf ../FIGURE_DESIGN_OVERVIEW_v2.2.pdf

audit:
	$(PYTHON) ../scripts/audit_figures_semantic.py --root ..

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk
