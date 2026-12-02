# MIST-MUOT

This repository contains the source code, input data, simulation models, and analysis notebooks for the MIST-MUOT framework. It provides the computational materials for reproducing the numerical experiments, biological analyses, independent validation, and survival analysis presented in the study.

## Repository Structure

The repository is organized as follows:

```text
MIST-MUOT/
│
├── MIST_MUOT/
│   └── Core implementation of the MIST-MUOT framework
│
├── BRFA_notebook/
│   └── Analysis notebooks for the BRFA melanoma dataset
│
├── data_BRFA/
│   └── Input data for the BRFA melanoma analysis
│
├── GBM_notebook/
│   └── Analysis notebooks for the GBM dataset
│
├── data_GBM/
│   └── Input data for the GBM analysis
│
├── Simulated_notebook/
│   └── Analysis notebooks for the simulated dataset
│
├── Simulated_input_data/
│   └── Input data for the simulation experiments
│
├── Simulated_input_data_aligned/
│   └── Spatially aligned input data for the simulation experiments
│
├── Simulated-data-model/
│   └── Models for generating synthetic data
│
├── data_simulation/
│   └── Simulation data used in the numerical experiments
│
├── fig4d_Independent_validation/
│   └── Independent validation of candidate genes (Figure 4d)
│
├── fig4e_and_f_survival_data/
│   └── TCGA-SKCM cohort data and survival analysis (Figures 4e,f)
│
├── BRFA_REAL_defined_classifier.npz
│   └── Saved classifier artifact for the BRFA analysis
│
├── MIST_MUOT.zip
│   └── Compressed archive of the MIST_MUOT source package
│
├── fig4d_Independent_validation.zip
│   └── Compressed archive of the independent validation data and code
│
├── fig4e_and_f_survival_data.zip
│   └── Compressed archive of the survival analysis data and code
│
└── README.md
    └── Repository documentation
```

## Description of Main Components

### 1. Core Framework

- **`MIST_MUOT/`**: Contains the core source code and implementation of the MIST-MUOT framework, including the model components and computational modules.

### 2. Biological Datasets

**BRFA Melanoma Dataset**

- **`BRFA_notebook/`**: Jupyter notebooks for data processing, model training, and downstream analyses using the BRFA melanoma dataset.
- **`data_BRFA/`**: Corresponding input data required for the BRFA analyses.

**Glioblastoma (GBM) Dataset**

- **`GBM_notebook/`**: Jupyter notebooks for data processing, model training, and downstream analyses using the glioblastoma dataset.
- **`data_GBM/`**: Corresponding input data required for the GBM analyses.

### 3. Simulation Experiments

- **`Simulated_notebook/`**: Jupyter notebooks for the simulation experiments and evaluation of model performance.
- **`Simulated_input_data/`**: Input data used in the simulation experiments.
- **`Simulated_input_data_aligned/`**: Spatially aligned input data used in the simulation experiments.
- **`Simulated-data-model/`**: Mathematical and computational models used to generate synthetic datasets.
- **`data_simulation/`**: Simulation data used for model training and numerical evaluation.

### 4. Independent Validation and Survival Analysis

These directories contain the additional analyses supporting the biological findings presented in Figure 4.

- **`fig4d_Independent_validation/`**: Code and associated data for the independent validation of candidate genes identified by MIST-MUOT (Figure 4d).

- **`fig4e_and_f_survival_data/`**: TCGA-SKCM cohort data and analysis scripts for evaluating the prognostic associations of candidate genes, including Cox regression and Kaplan–Meier survival analysis (Figures 4e and 4f).

## Reproducibility

The notebooks are organized according to the corresponding datasets and analyses. The associated input data are provided in the respective data directories.

For each analysis, please refer to the corresponding Jupyter notebook for the data preprocessing procedures, model configuration, and computational workflow.


