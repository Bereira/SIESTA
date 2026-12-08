# `SIESTA`: Statistical matchIng between rEal and Synthetic sTellar PopulAtions

The `SIESTA` code is a Python tool developed to statistically fit the global parameters of star clusters, i.e., their metallicities, ages, distances, extinction coefficients, and binary fractions. The code is based on the comparison between the stellar distribution in the observed color-magnitude diagram (CMD) and distributions from synthetic populations. It allows for a flexible choice of photometric system and stellar evolution models.

A complete description of the code can be found at [Ferreira et al., 2024](https://academic.oup.com/mnras/article/533/4/4210/7746770). An important update can be found in Appendix B of [Ferreira & Barbuy, 2026](https://iopscience.iop.org/article/10.3847/1538-3881/aec1dd).

## Using and referencing `SIESTA`

`SIESTA` is available in the GNU General Public License, version 3.0 (more details in the `LICENSE` file). If you use SIESTA, we kindly ask that you cite the original paper:

```
@article{10.1093/mnras/stae2055,
    author = {Ferreira, Bernardo P L and Jr., João F C Santos and Dias, Bruno and Maia, Francisco F S and Kerber, Leandro O and Gardin, João Francisco and Oliveira, Raphael A P and Westera, Pieter and Rocha, João Pedro S and Souza, Stefano O and Hernandez-Jimenez, Jose A and Santrich, Orlando Katime and Villegas, Angeles Pérez and Garro, Elisa R and Baume, Gustavo L and Fernández-Trincado, José G and de Bórtoli, Bruno and Parisi, Maria Celeste and Bica, Eduardo},
    title = "{The VISCACHA Survey – XI. Benchmarking SIESTA: a new synthetic CMD fitting code}",
    journal = {Monthly Notices of the Royal Astronomical Society},
    volume = {533},
    number = {4},
    pages = {4210-4233},
    year = {2024},
    month = {08},
    issn = {0035-8711},
    doi = {10.1093/mnras/stae2055},
    url = {https://doi.org/10.1093/mnras/stae2055},
    eprint = {https://academic.oup.com/mnras/article-pdf/533/4/4210/59075798/stae2055.pdf},
}
```

In the `Changelog` you can find the changes performed in the code. Significant changes are usually associated with scientific papers. If you find any of the features described in them useful, consider citing them as well. 

## Setting up your environment

To run `SIESTA` properly you will need several Python libraries. The `siesta.yml` file can be used to set up an environment for running the code. For [Anaconda](https://anaconda.org/) users, you can create the environment by running, in a terminal with Anaconda activated:

```
conda env create -f siesta.yml
```

You can then activate the environment by running:

```
conda activate siesta
```

Alternatively, you can open the `siesta.yml` and download each library manually. 

You will also need to be able to run [Jupyter Notebooks](https://jupyter.org/) in your computer. If you don't have it already installed, you can download it by running, with the `siesta` enviroment activated:

```
conda install jupyter
```

This will allow you to use the Notebooks in this environment by running:

```
jupyter notebook
```


## Downloading isochrones

To run `SIESTA` you will need a grid of isochrones with uniform spacing in $\log Age$ and $[M/H]$. The isochrones must be stored individually as comma-separated `.dat` files in metallicity-discriminated directories, following the naming convention `some_path/mh_value/logage_value`, with `n` replacing `-` and `d` replacing `.`. The number of decimal cases should be consistend and determined by the spacing of the grid.

For instance, an $[M/H]=-0.50$ isochrone with $\log{\rm age}=9.50$ in a grid where both these parameters are spaced by $0.01\,{\rm dex}$ should be stored as `some_path/MHn0d50/logAge9d50`.

## Characterizing a star cluster

To characterize a given star cluster, start by running `Initialization.ipynb` Jupyter Notebook, where you'll define all the necessary inputs for performing the Markov Chain Monte Carlo (MCMC) sampling. 

After running the Notebook, you can perform the MCMC sampling by running:

```
python RunMCMCsampling.py PROJECT_NAME
```

replacing `PROJECT_NAME` with the name of your current project (defined in the `Initialization.ipynb` Notebook). 

To check your results after (or during) the sampling process, run the `ChainAnalysis.ipynb` Notebook. Keep in mind that for running this Notebook without issues, your MCMC chain must have, at least, 200 iterations. 

### Important warning for Windows users

The `SIESTA` code uses the [``multiprocessing``](https://docs.python.org/3/library/multiprocessing.html) package for parallelism during the MCMC sampling. The current implementation of the code is not stable on Windows machines. While running the Notebooks is perfectly safe on Windows, running the MCMCsampling will likely lead to crashes. If you intend on executing SIESTA on a Windows machine, we recommend using [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install).


## Example

We provide, in this repository, a decontaminated Gaia DR3 catalog for the cluster NGC 6366 (taken from [Hunt & Reffert, 2023](https://www.aanda.org/articles/aa/full_html/2023/05/aa46285-23/aa46285-23.html)) as well as a minimum sample of [PARSEC+COLIBRI isochrones](https://stev.oapd.inaf.it/cgi-bin/cmd_3.9). The `Initialization.ipynb` Notebook comes already filled with the parameters needed to reproduce the results presented in [Ferreira & Barbuy, 2026](https://iopscience.iop.org/article/10.3847/1538-3881/aec1dd).

This example is meant to give you an intuition into how to run SIESTA and in how isochrones should be stored.