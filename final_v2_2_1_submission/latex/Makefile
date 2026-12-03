# Portable Makefile for UARCap v2.2.1 LaTeX Publication Project
PDFLATEX ?= pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX   ?= bibtex
PYTHON   ?= python

.PHONY: all receipt figures main supp overview docx audit clean

all: receipt figures main supp overview docx audit

receipt:
	$(PYTHON) ../scripts/recompute_n4_gen_letter_cgm.py --root ..

figures: receipt
	$(PYTHON) ../scripts/generate_publication_figures.py --root ..

main: UARCap_Manuscript_v2.2.1.tex REFERENCES_VERIFIED_v2.bib figures
	$(PDFLATEX) UARCap_Manuscript_v2.2.1.tex
	$(BIBTEX) UARCap_Manuscript_v2.2.1
	$(PDFLATEX) UARCap_Manuscript_v2.2.1.tex
	$(PDFLATEX) UARCap_Manuscript_v2.2.1.tex
	cp UARCap_Manuscript_v2.2.1.pdf ../UARCap_Manuscript_v2.2.1_Publication.pdf

supp: Supplementary_Materials_v2.2.1.tex figures
	$(PDFLATEX) Supplementary_Materials_v2.2.1.tex
	$(PDFLATEX) Supplementary_Materials_v2.2.1.tex
	cp Supplementary_Materials_v2.2.1.pdf ../Supplementary_Materials_v2.2.1.pdf

overview: FIGURE_DESIGN_OVERVIEW_v2.2.1.tex figures
	$(PDFLATEX) FIGURE_DESIGN_OVERVIEW_v2.2.1.tex
	$(PDFLATEX) FIGURE_DESIGN_OVERVIEW_v2.2.1.tex
	cp FIGURE_DESIGN_OVERVIEW_v2.2.1.pdf ../FIGURE_DESIGN_OVERVIEW_v2.2.1.pdf

docx: main
	$(PYTHON) ../scripts/build_v2_2_1_docx.py --root ..

audit: main supp overview docx
	$(PYTHON) ../scripts/audit_figures_semantic.py --root ..

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk *.pdf
