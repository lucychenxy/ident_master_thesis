# Learning Robot Workspace Representations with Neural Fields


This repository is the software source of Xinyu Chen's master thesis.

**Title:** Learning Robot Workspace Representations with Neural Fields\
**Author:** Xinyu Chen\
**Advisor:** Jonathan Külz\
**Supervisor:** Prof. Dr.-Ing. Matthias Althoff\
**Submission:** 24. June 2024

### Important Files:
- `/data_generation/RobotsGen/robot_gen_console.ipynb` (used to construct robots)
- `/data_generation/RobotsGen/robot_gen_ood.ipynb` (used to construct robots with ood specifications)
- `/data_generation/data_gen_pddf.py` (includes all related functions to sample EEF positions in the workspace of a robot)
- `/data_generation/data_postprocess*` (include functions for post-processing)
- `/data_generation/data_generation_pipeline_mp.py` (implement workspace sampling with multiprocessing)
- `/data_generation/Studies/display_ws_funcs.py` (includes all display functions for visualization)
- `/data_generation/vis_samples.ipynb` (visualization of samples and data processing)
- `/dataset/only_o_j_3_6_DOF_v2/*` (includes data and robot lists/dictionaries to group the robots)
- `/dataset/ood_data/*` (out-of-distribution data)
- `/final_models/*` (trained models (reachability & dexterity) and their test results)
- `/models/*` (scripts to construct neural fields)
- `/evaluation.py` (scripts to evaluate a single sample or a whole test set)
- `/train_optuna.py` (used for optimizing hyperparameters of the reachability network with Optuna)
- `/train_reachability.py` (used for training reachability model)
- `/train_dexterity.py` (used for training dexterity model)
- `/vis_predicted_ws.ipynb` (visualization of the final results)

**Notes:** 
- The dataset is stored in LRZ Sync&Share. Please contact the author xinyu-lucy.chen@tum.de for access.
- The other files in the folder `/data_generation/Studies/` are trial scripts for data generation to determine sampling factors or test functionality. They are not applied in the final generation process.

# Installation:
1. Clone repository
2. Initialize submodule timor-python
3. Create anaconda environment from `/environment.yml`
4. Install submodule timor-python (or use current version of timor-python with pip)