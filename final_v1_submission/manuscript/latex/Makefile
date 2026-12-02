all: UARCap_Manuscript_v1.0.pdf Supplementary_Materials.pdf

UARCap_Manuscript_v1.0.pdf: UARCap_Manuscript_v1.0.tex REFERENCES_VERIFIED.bib
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v1.0.tex
	bibtex UARCap_Manuscript_v1.0
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v1.0.tex
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v1.0.tex

Supplementary_Materials.pdf: Supplementary_Materials.tex
	pdflatex -interaction=nonstopmode Supplementary_Materials.tex
	pdflatex -interaction=nonstopmode Supplementary_Materials.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc
