import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from pathlib import Path

RESULTS_FOLDER_BINARY = Path(__file__).resolve().parent / 'binary' / 'precision_best'
RESULTS_FOLDER_REG = Path(__file__).resolve().parent / 'manip_ind' 

with open(RESULTS_FOLDER_BINARY / 'avg_precisions.json') as file:
    avg_precisions = json.load(file)

with open(RESULTS_FOLDER_BINARY / 'avg_recalls.json') as file:
    avg_recalls = json.load(file)

joint_group = list(avg_precisions.keys())[:6]
module_group = list(avg_precisions.keys())[6:]

joint_recalls = list(avg_recalls.values())[:6]
joint_precisions = list(avg_precisions.values())[:6]
module_recalls = list(avg_recalls.values())[6:]
module_precisions = list(avg_precisions.values())[6:]

fig, axes = plt.subplots(2, 1, figsize=(8,6))

# plot bar chart according to the num of joints
group_names = joint_group + joint_group
subgroups = ['recall']*6 + ['precsion']*6
data_values = joint_recalls + joint_precisions
    
sns.barplot(x=group_names, y=data_values, ax=axes[0], hue=subgroups, width=0.6)

for p in axes[0].patches: # Add value annotations to the bars
    axes[0].annotate(format(p.get_height(), '.2f'), 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha = 'center', va = 'center', 
                xytext = (0, 3), 
                textcoords = 'offset points',
                fontsize = 6)
    
axes[0].set_title(f'Group results regarding the number of joints')
axes[0].legend(bbox_to_anchor=(0, 1), loc='upper left', fontsize='small')
#axes[0].tick_params(axis='x', rotation=30)

# plot bar chart according to the num of modules
group_names = module_group + module_group
subgroups = ['recall']*7 + ['precsion']*7
data_values = module_recalls + module_precisions
    
sns.barplot(x=group_names, y=data_values, ax=axes[1], hue=subgroups, width=0.7)

for p in axes[1].patches: # Add value annotations to the bars
    axes[1].annotate(format(p.get_height(), '.2f'), 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha = 'center', va = 'center', 
                xytext = (0, 3), 
                textcoords = 'offset points',
                fontsize = 6)
    
axes[1].set_title(f'Group results regarding the number of modules')
axes[1].legend(bbox_to_anchor=(0, 1), loc='upper left', fontsize='small')
#axes[1].tick_params(axis='x', rotation=15)

#plt.tight_layout()  # Adjust layout for better spacing
plt.subplots_adjust(hspace=0.3) 
plt.figtext(0.085, 0.01, "Total Recall: 0.890\nTotal Precision: 0.897", ha='left', fontsize=11)
plt.savefig('group_results.png', dpi=600)
plt.show()
