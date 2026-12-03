# UARCap v2.3.1 B+ Non-Recomputing Makefile
# Never invokes recompute_n4_gen_letter_cgm.py or alters frozen receipts.

PDFLATEX ?= pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX   ?= bibtex
PYTHON   ?= python

MAIN = UARCap_Manuscript_v2.3.1_BPLUS
SUPP = Supplementary_Materials_v2.3.1_BPLUS
OVER = FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS

.PHONY: all figures pdfs companions audit clean

all: figures pdfs companions audit

figures:
	$(PYTHON) ../scripts/generate_publication_figures.py --root ..

pdfs: $(MAIN).pdf $(SUPP).pdf $(OVER).pdf
	cp -f $(MAIN).pdf ../$(MAIN)_Publication.pdf
	cp -f $(SUPP).pdf ../$(SUPP).pdf
	cp -f $(OVER).pdf ../$(OVER).pdf

$(MAIN).pdf: $(MAIN).tex REFERENCES_VERIFIED_v2.3.1_BPLUS.bib
	$(PDFLATEX) $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(PDFLATEX) $(MAIN).tex
	$(PDFLATEX) $(MAIN).tex

$(SUPP).pdf: $(SUPP).tex
	$(PDFLATEX) $(SUPP).tex
	$(PDFLATEX) $(SUPP).tex

$(OVER).pdf: $(OVER).tex
	$(PDFLATEX) $(OVER).tex
	$(PDFLATEX) $(OVER).tex

companions: $(MAIN).pdf
	$(PYTHON) ../scripts/export_v2_3_1_bplus_companions.py --root ..

audit: companions
	$(PYTHON) ../scripts/audit_v2_3_1_bplus.py --root ..

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc
