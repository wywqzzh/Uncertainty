"""Fit or replay the six Belief-Guided Search groups."""

if __package__:
    from .fit_batch import fit_formal
else:
    from fit_batch import fit_formal


def main():
    fit_formal(15, __doc__)


if __name__ == "__main__":
    main()
