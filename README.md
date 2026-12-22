# SCOPE

SCOPE estimates the relative hazard of death after resection of hepatocellular carcinoma. **SCOPE-MRI** uses six preoperative MRI sequences. The five-variable **SCOPE-Clinical** model combines the MRI score with tumour diameter, tumour count, serum alpha-fetoprotein (AFP) and the continuous albumin–bilirubin (ALBI) score. Postoperative histology guides MRI training only.

[中文操作指南](docs/pipeline.md) · [Configuration](configs/scope.yaml) · [Example inputs](data/) · [Tests](tests/)

## Research use

**Version 0.2.0** includes code for training, inference and evaluation. Patient-level datasets and pretrained weights are not included. The accompanying eight-centre retrospective study included 2,780 patients and evaluated SCOPE in one internal test cohort (n = 388) and seven external test cohorts (n = 1,489). SCOPE is intended for research use only; prospective validation and interventional studies are required before clinical use.

## Model overview

[![Figure 1. Cohorts, data acquisition, pathology-guided MRI training, preoperative risk assessment and model evaluation](docs/figures/figure-1.png)](docs/figures/figure-1.png)

**Figure 1. Study design and overview of the SCOPE models.**
**A** Development (n = 903) and internal testing (n = 388) at EHBH-YP and external testing at seven centres (n = 1,489). **B** Data collection and follow-up. **C** Histology guided training only. SCOPE-MRI used preoperative MRI alone; the five-variable SCOPE-Clinical added maximum tumour diameter, tumour multiplicity, ln(AFP) and ALBI. **D** Model comparisons, interpretation and exploratory RNA-seq analysis.

<details>
<summary>Figure 1D RNA-seq cohort</summary>

The RNA-seq comparison included 52 patients from the EHBH-AT cohort, stratified into high-risk and low-risk groups according to their SCOPE-MRI scores. The CPU demo does not reproduce the study results or figure panels.

</details>

| Stage | Inputs | Implementation | Output |
|---|---|---|---|
| Lesion preparation | Preoperative MRI and a reviewed index lesion mask | Optional external nnU-Net v2 segmentation, rigid registration to the portal venous phase (PVP), common crop | Six aligned volumes per patient |
| Pathology supervision | Postoperative H&E from training patients, OS and censoring | External Prov-GigaPath tile and slide encoding, gated attention across slides, Cox training | Frozen patient-level reference embedding |
| SCOPE-MRI | Six MRI crops, training OS and optional reference | Independent sequence encoders with a common MARS initialisation, concatenation and patient projection, Cox loss with training-only alignment | MRI log relative hazard |
| SCOPE-Clinical | Standardised MRI score, maximum diameter, tumour count, serum AFP and continuous ALBI score | Five-variable Cox regression with development-set scaling and frozen coefficients | Combined log relative hazard |

The five-variable feature schema is `mri_score`, `diameter_cm`, `tumour_count>=2`, `ln(afp_ng_ml)` and `albi_score`. ALBI retains its original continuous scale and may be negative. The accompanying study reported the following fitted linear predictor, where `D` is diameter in cm, `M` is multiplicity (0/1), `A` is AFP in ng/mL, `L` is ALBI and `F` is standardised SCOPE-MRI:

`eta = 0.053277 D + 0.642541 M + 0.054159 ln(A) + 0.603344 L + 1.066481 F`

These study coefficients document the reported model; the training workflow estimates new coefficients from the supplied development cohort rather than hard-coding them.

The MRI survival head and pathology alignment head branch from the **same fused MRI embedding**. A deployment checkpoint excludes the H&E model and the alignment head. Inference requires neither postoperative follow-up nor a pathology slide. SCOPE-MRI and SCOPE-Clinical each use a separate cut point learned on the training set. The scores have no fixed probability scale.

## Installation

Use Python 3.10–3.12 in a fresh environment. The following PowerShell commands install SCOPE and run the CPU demo.

~~~powershell
git clone https://github.com/HepatoAI-Lab/SCOPE.git
cd SCOPE
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scope_os demo --out outputs/demo
~~~

On Linux or macOS use the environment's bin/python executable. If the environment is active, the equivalent command is `scope-os demo --out outputs/demo`. Choose a new directory for each run.

The CPU demo checks training, prediction and evaluation on **32 training records and 32 held-out records**. It uses a fixed random seed, random image volumes and slide vectors, and a small convolutional network. No external models are required.

| Demo file | Contents |
|---|---|
| `model/scope.pt` | MRI network, clinical coefficients, scaling and cut points |
| `model/teacher.training-only.pt` | Pathology model for research inspection only |
| `model/training.local.json` | Seed, split counts, losses, file digests and hashed training IDs. Keep private. |
| `preoperative.csv` and `predictions.csv` | Label-free inference inputs and corresponding scores and risk groups |
| `evaluation/performance.csv` | Harrell C and cumulative/dynamic IPCW AUC per centre and model at 12, 24, 36, 48 and 60 months, with control counts |
| `evaluation/km.csv` | Stepwise Kaplan–Meier estimates and numbers at risk for each model, centre and risk group |

## Data contract

Use one de-identified ID per patient. Keep every slide and scan from a patient in the same split. The [example CSVs](data/) document the required headers.

| Task | Example | Required information |
|---|---|---|
| Prepare images | [MRI cases](data/mri_cases.example.csv) | Index lesion mask and T1WI, T2WI, DWI, AP, PVP and DP volumes |
| Train | [Cohort](data/cohort.example.csv), [slide embeddings](data/slides.example.csv), [manifest](data/scope_manifest.example.csv) | Centre, split, MRI crops, clinical variables, survival time and event indicator, plus matched H&E for paired training |
| Predict | [Preoperative inputs](data/preoperative.example.csv) | MRI crops and, for SCOPE-Clinical, maximum diameter in cm, tumour count, AFP in ng/mL and continuous ALBI score |
| Evaluate | [Follow-up](data/followup.example.csv) | Centre and months from resection to death or last contact. Use `death=1` for death and `death=0` for right censoring. |

## Main workflow

Read the [pipeline guide](docs/pipeline.md) before using real data. Prepare the manifests and a private copy of the YAML under the ignored `local/` directory. The MARS factory and paths in the example are placeholders for a compatible licensed implementation. The research configuration fails if required weights are missing. An external model is never silently replaced by the demo network.

~~~bash
scope-os manifest --mri local/images.csv --cohort local/cohort.csv --slides local/slide_embeddings.csv --out local/patients.csv
scope-os train --config local/scope.yaml --manifest local/patients.csv --alignment paired --device cuda --out outputs/paired
scope-os predict --checkpoint outputs/paired/scope.pt --manifest local/preoperative.csv --device cuda --out outputs/scores.csv
scope-os evaluate --predictions outputs/scores.csv --followup local/followup.csv --out outputs/eval
~~~

For matched comparisons use `--alignment none` to train without H&E or `--alignment shuffled` for a fixed, mismatched training pairing. Keep the development split, random seed, MRI initialisation, epoch count and held-out evaluation protocol identical. The separate `--mri-only` switch skips clinical fusion. It does not change the alignment strategy.

## Tests

From the repository root, run the checks in the same Python environment used for installation.

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check scope_os scripts tests
~~~

## Research limitations

- The code estimates relative risk. Absolute survival probabilities would require a separately estimated and validated baseline survival function.
- The default clinical fit uses in-sample development MRI scores. Prespecify how to assess optimism, evaluate held-out performance and review calibration before making any clinical claims.
- The example hyperparameters, shape conventions and median cut points are implementation choices to verify against the study protocol. No manuscript result is hard-coded.
- Keep datasets, logs, local paths and checkpoints private. Only load trusted source code, configuration and checkpoints. Verify the cohort split and image identity independently.
- External segmentation, slide and MRI encoders have their own access terms. Tests exercise their interfaces with stubs. Actual pretrained models require separate end-to-end verification.

## Attribution and license

Adapted from [HepatoAI-Lab/PAIR-TLS](https://github.com/HepatoAI-Lab/PAIR-TLS/tree/63ba8b47eba22d43bf34e832733d8cddb21595f9). This version retains the upstream licence and attribution, reuses preprocessing and attention components, and replaces the binary TLS workflow with survival modelling. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
