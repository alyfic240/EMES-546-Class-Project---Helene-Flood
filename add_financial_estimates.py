import pandas as pd
import numpy as np

df = pd.read_csv("/proj/characklab/projects/mzolotor/ENVR_546/final/raw_data/redcross_NSI_damage_levels.csv", 
    low_memory = False)

df = df[["objectid","dwelling","x","y","observation_id", "redcross_id", "parcel_id", "nsi_id","bid", "occtype", 
    "val_cont", "val_struct", "x_nsi", "y_nsi", "damage_present", "damage_ordinal", "damage_source", "mobile_home", 
    "geometry"]]
    
df["fraction_lost"] = np.nan    
df["value_lost"] = np.nan

for i in df.index:
    damage = df.loc[i, "damage_ordinal"]
    
    if damage == 0:
        x = 0
    elif damage == 1:
        x = .02
    elif damage == 2:
        x = .15057
    elif damage == 3:
        x = .16521
    elif damage == 4:
        x = 1
    df.loc[i, "fraction_lost"] = x
    df.loc[i,"value_lost"] = x*df.loc[i,"val_struct"]
    
df.to_csv("/proj/characklab/projects/mzolotor/ENVR_546/final/financial_estimates/value_lost.csv", index = False)


