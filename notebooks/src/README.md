# Notebook sources

Each tutorial notebook in `notebooks/` is built from the percent-format Python file of the same name here (the format
jupytext also reads). Edit these files, not the `.ipynb`, then rebuild and run with `make notebooks` (or one of
them: `make notebooks NB=10_alignment`). The normal test suite checks that every notebook matches its source.
