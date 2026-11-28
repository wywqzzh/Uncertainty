.PHONY: all clean

all:
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build -jobname=path_decision_slides main.tex
	cp build/path_decision_slides.pdf path_decision_slides.pdf

clean:
	latexmk -C -outdir=build -jobname=path_decision_slides main.tex
