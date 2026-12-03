.PHONY: all manuscript supp clean

all: manuscript supp

manuscript:
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v2.0.tex
	bibtex UARCap_Manuscript_v2.0 || true
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v2.0.tex
	pdflatex -interaction=nonstopmode UARCap_Manuscript_v2.0.tex

supp:
	pdflatex -interaction=nonstopmode Supplementary_Materials_v2.0.tex
	pdflatex -interaction=nonstopmode Supplementary_Materials_v2.0.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc
