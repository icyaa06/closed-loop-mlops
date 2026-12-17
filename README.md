# Closed-loop model update evaluation

Consolidated research notebooks and recorded results for stages00–18, including12b,15a/15b/15c and16b. The canonical notebook directory contains23 files. Earlier failed alternatives, empty drafts and machine-specific execution supervisors are excluded.

## Read the results

- [Novelty review and closest work](paper/NOVELTY_REVIEW_RU.md)
- [Verified bibliography](paper/BIBLIOGRAPHY_IEEE.md)
- [Saved-result robustness audit](results/analysis/robustness_audit/ROBUSTNESS_AUDIT_RU.md)

- [Paper handoff and writing guide](PAPER_HANDOFF_RU.md)

- [Notebook index](notebooks/index.json)
- [Stage17: completed independent evaluation](notebooks/17_independent_evaluation_results.ipynb)
- [Stage18: research results](notebooks/18_research_results.ipynb)
- [Technical results](results/analysis/RESULTS_RU.md)
- [Additional mechanism and prediction analysis](results/analysis/enhancement/ENHANCED_RESULTS_RU.md)
- [Formal properties and scope](results/analysis/enhancement/FORMAL_PROPERTIES_RU.md)

## Completed scope

- Stage15:96 trajectories,4608 development observations,4 architectures and4 policies.
- Stage14:24 additional trajectories using a fixed historical initial model.
- Independent primary evaluation:120 trajectories,1440 logical observations,279 unique prediction cases,12630 official images per case; initial and terminal snapshots.
- Stage16 and16b development sensitivity/diagnostic results are retained separately.
- Optional held-out evaluation was stopped for resource budget. Partial prediction packets are in `results/secondary_partial` and are excluded from primary conclusions. The original full longitudinal official-test programme is not claimed complete.

## Directory layout

`notebooks/`: one canonical notebook per stage/substage, including recorded historical outputs. `src/` and `tests/`: research implementation and tests. `configs/` and `data/splits/`: experimental design and image/group split manifests. `results/metrics/`: recorded development metrics, journals and diagnostic prediction tables. `results/official_primary/`: completed independent prediction packets. `results/analysis/`: paper tables, figures and descriptive uncertainty.

## Execution and reproducibility

The two result-presentation notebooks17/18 only read supplied results. Historical notebooks00–16b contain training and inference code; running all their cells can repeat expensive computations. Their recorded outputs are retained. A clearly marked portable root-setup cell has been added without fabricating execution counts for it.

Raw image datasets, trained model tensor files, installed environments and disposable tensor/execution caches are not versioned in this repository. Dataset manifests, model checkpoint digests and experiment parameters are retained. Repeating training requires the GTSRB images and the recorded dependencies; reproducing the published tables from saved predictions does not require model training.

This is a portable export: machine-specific paths and operator notes are normalized. Numerical measurements, labels, policy decisions and checkpoint digests are preserved. Recorded protocol/source hashes identify the original experiment versions; the export manifests bind the normalized distributed representations. The original sealed evidence packages are retained separately and have not been rewritten.

## Paper preparation

Complete the author-controlled [Acknowledgments](paper/acknowledgments.tex) before submission. See [paper outline](paper/OUTLINE.md) for the six-page conference layout and claims supported by these results.

## Notebook inventory

| Stage | Notebook | Record |
|---|---|---|
| 00 | [00_project_setup.ipynb](notebooks/00_project_setup.ipynb) | complete development stage |
| 01 | [01_gtsrb_dataset_analysis.ipynb](notebooks/01_gtsrb_dataset_analysis.ipynb) | complete development stage |
| 02 | [02_initial_training_v2.ipynb](notebooks/02_initial_training_v2.ipynb) | complete development stage |
| 03 | [03_retraining_and_model_registry_fixed.ipynb](notebooks/03_retraining_and_model_registry_fixed.ipynb) | complete development stage |
| 04 | [04_experiment_infrastructure.ipynb](notebooks/04_experiment_infrastructure.ipynb) | complete development stage |
| 05 | [05_corruptions_and_drift_scenarios.ipynb](notebooks/05_corruptions_and_drift_scenarios.ipynb) | complete development stage |
| 06 | [06_corruption_calibration_and_validation_gates.ipynb](notebooks/06_corruption_calibration_and_validation_gates.ipynb) | complete development stage |
| 07 | [07_controlled_gate_experiment.ipynb](notebooks/07_controlled_gate_experiment.ipynb) | complete development stage |
| 08 | [08_retraining_sensitivity_analysis.ipynb](notebooks/08_retraining_sensitivity_analysis.ipynb) | complete development stage |
| 09 | [09_controlled_gate_experiment_v2.ipynb](notebooks/09_controlled_gate_experiment_v2.ipynb) | complete development stage |
| 10 | [10_protocol_freeze_and_multiseed_experiments.ipynb](notebooks/10_protocol_freeze_and_multiseed_experiments.ipynb) | complete development stage |
| 11 | [11_feature_extraction_and_mmd_detection.ipynb](notebooks/11_feature_extraction_and_mmd_detection.ipynb) | complete development stage |
| 12 | [12_drift_detection_evaluation.ipynb](notebooks/12_drift_detection_evaluation.ipynb) | complete development stage |
| 12b | [12b_mmd_detector_robustness.ipynb](notebooks/12b_mmd_detector_robustness.ipynb) | complete development stage |
| 13 | [13_full_closed_loop_integration.ipynb](notebooks/13_full_closed_loop_integration.ipynb) | complete development stage |
| 14 | [14_multiscenario_closed_loop.ipynb](notebooks/14_multiscenario_closed_loop.ipynb) | complete development stage |
| 15a | [15a_independent_initial_seeds.ipynb](notebooks/15a_independent_initial_seeds.ipynb) | complete development stage |
| 15b | [15b_architecture_initial_models.ipynb](notebooks/15b_architecture_initial_models.ipynb) | complete development stage |
| 15c | [15c_paired_architecture_comparisons.ipynb](notebooks/15c_paired_architecture_comparisons.ipynb) | complete development stage |
| 16 | [16_robustness_and_sensitivity.ipynb](notebooks/16_robustness_and_sensitivity.ipynb) | complete development stage |
| 16b | [16b_interaction_diagnostic.ipynb](notebooks/16b_interaction_diagnostic.ipynb) | complete development stage |
| 17 | [17_independent_evaluation_results.ipynb](notebooks/17_independent_evaluation_results.ipynb) | Completed primary subset; optional held-out evaluation stopped |
| 18 | [18_research_results.ipynb](notebooks/18_research_results.ipynb) | Completed terminal analysis and descriptive mechanism extension |
