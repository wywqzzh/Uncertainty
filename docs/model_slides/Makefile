.PHONY: all clean

all:
	python3 prepare_panels.py
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build -jobname=model_slides main.tex
	cp build/model_slides.pdf model_slides.pdf

clean:
	latexmk -C -outdir=build -jobname=model_slides main.tex
