# How Large Language Models Misrepresent American Climate Opinions

Code, model responses, and analysis scripts for Kim, Wang, Janssen, and Anderies (2026), "How Large Language Models Misrepresent American Climate Opinions," *Technology in Society*.

We built a demographic persona for each respondent in our sample of the Climate Change in the American Mind (CCAM) survey, asked six large language models to answer 20 climate opinion questions as that persona, and compared each answer with the respondent's own. The repository holds the code that builds the personas and queries the models, every model response, and the R Markdown file that produces the paper's tables and figures, so that anyone who downloads the CCAM data can reproduce the analysis.

> **Note on region.** Because of a data-loading error, the persona prompts in the main analysis stated "You live in the United States" for every respondent instead of the respondent's region. The Methods footnote in the paper describes the error and shows that it does not change the findings.

## Contents

    llm-climate-opinion-techis/
    ├── src/                     # builds the personas, queries the models, validates and reruns failed responses
    ├── config/                  # persona template, demographic labels, the 20 survey items, model settings
    ├── results.tar.gz           # every model response (53 CSV files); expand before knitting
    ├── analysis/
    │   ├── analysis.Rmd         # produces every table and figure in the paper
    │   ├── tables/              # LaTeX tables, overwritten on each knit
    │   └── figs/                # figures
    ├── scripts/
    │   └── restore_ccam_columns.py   # puts the survey columns back into the result files
    ├── data/
    │   └── climate_survey_sample_public.csv   # invented 10-row file for testing the code
    ├── setup_persona_sens.sh    # sets up a working copy for the Appendix D.5 runs
    ├── api_keys.example.yaml
    └── requirements.txt

The CCAM survey data are not included, because the Yale Program on Climate Change Communication does not permit their redistribution. For the same reason, we removed every survey-derived column from the result files, including the respondents' answers, their demographic attributes, and the persona and prompt text, and kept the respondent ID (`case_id`) and the model responses. We also left out the rendered analysis report (`analysis.html`), which prints survey rows. The next section explains how to download the survey data and put those columns back.

## Restoring the survey columns

The analysis needs the CCAM survey data, which you download from the Yale Program on Climate Change Communication at https://osf.io/jw79p/. We used `CCAM SPSS Data 2008-2024.sav`, downloaded on 4 July 2025 and converted to CSV in R with the haven package. The OSF project now hosts the 2008–2025 release instead; we will add a conversion script, checked against that release, in a later version of this repository. The analysis uses wave 31 (December 2024), and earlier waves serve only to bound between-wave movement in item means.

Save the converted file as `data/climate_survey_sample.csv`, then run the following from the repository root:

    pip install -r requirements.txt
    tar -xzf results.tar.gz
    python scripts/restore_ccam_columns.py --ccam data/climate_survey_sample.csv

The script rewrites the result files in place. With the file we used, it rebuilds every column the analysis reads exactly; its docstring lists the two columns, neither read by the analysis, that come back different. To reproduce the tables and figures, install the R package `pacman`, which loads or installs every other package the notebook needs, and knit the notebook from the `analysis/` folder:

    Rscript -e 'install.packages("pacman")'
    Rscript -e 'rmarkdown::render("analysis.Rmd")'

Knitting writes `analysis.html`, which prints survey rows, so do not redistribute it; the CCAM terms that keep the survey data out of this repository apply to that file as well.

## License

The code is released under the MIT License (`LICENSE`). The model responses in `results.tar.gz` and the tables and figures in `analysis/` are released under CC BY 4.0 (`LICENSE-DATA`). Neither license covers the CCAM survey data or the CCAM item wording reproduced in `config/questions.yaml`, both of which remain subject to the terms of the Yale Program on Climate Change Communication.

## Citation

If you use this repository, please cite the article and the archived version of the repository:

Kim, S., Wang, J., Janssen, M. A., & Anderies, J. M. (2027). How large language models misrepresent American climate opinions. *Technology in Society*, *91*(1), Article 103638. https://doi.org/10.1016/j.techsoc.2026.103638

Kim, S., Wang, J., Janssen, M. A., & Anderies, J. M. (2026). *Code and model responses for "How Large Language Models Misrepresent American Climate Opinions"* [Software and data]. Zenodo. https://doi.org/10.5281/zenodo.24957711

Questions about the code or data: Sola Kim (sola [at] asu [dot] edu).
