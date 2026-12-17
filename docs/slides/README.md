# How Beliefs Guide Multistep Planning in Macaques

[PowerPoint with speaker notes](belief_search.pptx) · [PDF](belief_search.pdf) · [Build script](build.py)

The title page is followed by the interactive contents on slide 2. During the PowerPoint slide show, select the section number on a divider or the section heading on a content slide to return to the contents.

| Section | Divider | Slides |
|---|---:|---|
| Multi-step planning task and behavioral performance | 3 | Slide 4 shows the task structure and experimental procedure. Slides 5 and 6 share the title “Behavioral performance in monkeys” and show [Figure 1c–e](../../paper/figure1/README.md). |
| Tree search with Bayesian belief updating | 7 | Slides 8–14 introduce the [model and its three decisions](../../paper/figure2/caption.md). Slide 15 combines [Figure 2a–c](../../figures/paper/figure2/). |
| Bayesian model performance in prediction and simulation | 16 | Slides 17–18 show how beliefs contribute to behavioral prediction. Slides 19–21 compare simulated and observed planning strategies using [Figure 3](../../figures/paper/figure3/). |
| Belief-guided exploration and choice | 22 | Slide 23 shows [gaze preferences](../../figures/paper/figure4/a_sibling_comparison.png). Slide 24 illustrates sensitivity using node 7. Slide 25 compares [behavioral coefficients](../../figures/paper/figure4/b_behavior_softmax.png) with [model sensitivities](../../figures/paper/figure4/c_sibling_weights.png). Slides 26–27 show [path choice](../../figures/paper/figure4/d_choice_comparison.png) and [differences between exploration and choice](../../figures/paper/figure4/ef_density.png). |
| Uncertainty-driven stopping strategies | 28 | Slides 29–31 cover [path value and stopping](../../figures/paper/figure5/figure5.pdf), [predictors of stopping](../../figures/paper/figure5/c_certainty_gain.png) and [search after finding a high-value path](../../paper/figure5/README.md). |
| Supplement | — | Slide 32 shows [validation CPD for 15 feature groups](../../figures/paper/figure5/supp/c_stop_cpd.png) across the four masked conditions. |

## Stopping curves on slides 29 and 30

[Figure 5a, b and d](../../paper/figure5/README.md) show standardized stopping probabilities. Each panel has separate logistic regressions for each monkey and data source. Only the intercept varies with contrast. All regressions include fixation count. Panel b adds the entropy of the path with the highest expected reward. Panel d includes both its entropy and its expected reward. These controls enter as continuous variables with common slopes across contrasts. Only the predictor on the horizontal axis is binned, in steps of two reward points for a and b and 0.1 uncertainty units for d.

Both curves use the same distribution of observed covariates within each monkey and panel. Error bars show 95% intervals from 10,000 paired session bootstrap samples. Panel c reports a separate analysis of the fitted stopping model.

## Refresh figures

The deck embeds all 26 main figures and one supplementary figure for offline viewing. It also links to the original PNGs in [figures/paper](../../figures/paper/) using relative paths. To update those images and export the PDF while keeping manual edits to titles, notes and slide order, run the following command from the repository root.

```bash
/home/zzh/anaconda3/bin/python docs/slides/build.py --sync-figures
```

If the results change, check the numbers in the speaker notes.

## Rebuild the deck

The following command replaces the entire PowerPoint file, including manual edits. Make permanent changes in [build.py](build.py) first.

```bash
/home/zzh/anaconda3/bin/python docs/slides/build.py
```

Slides 19–21, 23, 26, 27, 29 and 30 use the first closed-loop simulation per task. Figure 3 pairs all 50,262 tasks. The cross-stage analysis in Figure 4 covers 34,107 masked tasks. Figure 5a, b and d use 5,116 validation tasks across the four masked conditions. Panels e and f use observed behavior only. Panel c includes 7,540 validation trials across all five conditions. The supplement pools the four masked conditions and starts after the first exploratory fixation, leaving 5,112 validation trials.

The model diagrams are schematic. Text, trees, flow charts, histograms and matrices remain editable in PowerPoint. Each equation retains its TeX source in its alternative text. Building requires python-pptx, Matplotlib, NumPy, Pillow, Arial, LaTeX, dvipng and LibreOffice. The script uses existing figures and does not load trial data or evaluate models.
