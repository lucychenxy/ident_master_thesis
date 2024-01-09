"""
Sample robot: 3e9f6910-f1dc-454f-be69-ec54b006312d
topo: 'B', 'J1', 'L1', 'J1', 'I1', 'J1', 'I1', 'J1', 'L1', 'J1', 'I1', 'J1', 'eef'
geometry: 'i_length': 0.9, 'l_lengths': [0.3, 0.7]

as expected, area in which |x|<0.05 & |y|<0.05 & 0.05<z<0.4 should be a self-collided area.
"""

from pathlib import Path
import pandas as pd
from tqdm import tqdm
import json
from display_ws_funcs import displayAssembly

DATA_GEN_FOLDER = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(DATA_GEN_FOLDER))
from RobotsGen.parameterized_modules import *


DATA_FOLDER = DATA_GEN_FOLDER.parent / 'dataset' / 'only_o_j_3_6_DOF' / 'train'
ROB_ID = '3e9f6910-f1dc-454f-be69-ec54b006312d'
with open(DATA_FOLDER.parent / 'map_uuid_to_rob.json') as file:
    rob_dict = json.load(file)

ws_df = pd.read_parquet(DATA_FOLDER / f'rob_df_{ROB_ID}.parquet')
cartesian_coordis = ws_df['cartesian_pos'].dropna()
for idx, coordi in tqdm(enumerate(cartesian_coordis)):
    if abs(coordi[0]) <=0.05 and abs(coordi[1]) <= 0.05 and coordi[2]<0.4 and coordi[2]>0:
        print(coordi)
        print(ws_df.loc[idx]['joint_space'])


# ----- visualize collision -----
# Build robot
RADIUS = 0.05
rob_topo = rob_dict[ROB_ID]['topo']
rob_i_length = rob_dict[ROB_ID]['i_length']
rob_l_lengths = rob_dict[ROB_ID]['l_lengths']
db = get_parameterized_db(straight_joint=False)
i_link = db.by_id['I1']
l_link = db.by_id['L1']
joint = db.by_id['J1']
i_link.resize((RADIUS, rob_i_length))
l_link.resize ((RADIUS, rob_l_lengths[0], rob_l_lengths[1]))
joint.resize((RADIUS, 0.35, 0.5))

collision_configs = ws_df['joint_space'][ws_df['self_colli']==1]
displayAssembly(modules_id=rob_topo, modulesDB=db, random_config=False, spec_configs=collision_configs, sleep_time=0.01)


