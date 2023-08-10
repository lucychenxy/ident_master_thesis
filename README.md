# IDENT



## Overview

Note: files in archive folders were used during the project, but might not work anymore due to other changes

### Important Files:
- /data_generation/data_generation_pipeline_mp.py (used to generate the 1 million dataset)
- /data_generation/RobotsGen/robot_gen_random (used to generate the robots)
- /data/* (includes the datasets)
- data/robots_mio (1 million dataset, HINT: most file explorer can't handle opening robots_mio folder; if using PyCharm mark this folder as "Excluded")
- /data/robots_mio_subset/* (includes the 2k and 100k set)
- /Studies/* (includes study results for FK sampling in 2D and the data of the table used in the product presentation)
- /evaluation/* (includes files used to generate the evaluation part of the report)
- /train_optuna.py (used for finding hyperparameter with Optuna)
- /train_final.py (used for generating final models TODO: ?)

# Installation:
1. Clone repository
2. Initialize submodule timor-python
3. Create anaconda environment from /environment.yml
4. Install submodule timor-python (or use current version of timor-python with pip)
