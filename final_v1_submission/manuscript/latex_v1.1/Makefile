.PHONY: all manuscript supp clean

all: manuscript supp

manuscript:
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v1.1.tex
	bibtex UARCap_Manuscript_v1.1 || true
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v1.1.tex
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v1.1.tex

supp:
	pdflatex -interaction=nonstopmode Supplementary_Materials_v1.1.tex
	pdflatex -interaction=nonstopmode Supplementary_Materials_v1.1.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc
