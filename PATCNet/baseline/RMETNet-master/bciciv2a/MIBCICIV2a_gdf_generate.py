import numpy as np
import pandas as pd
from dataloader.general_processor_BCICIV import Utils
import os

dframe = pd.DataFrame

channela = ["Nz", "Fpz", "Fp1", "Fp2",
            "F7", "F3", "Fz", "F4", "F8",
            "T3", "C3", "Cz", "C4", "T4",
            "T5", "P3", "Pz", "P4", "T6",
            "O1", "Oz", "O2", "Iz"]

ns = 10
# Creating dict to store original data and modified data
# ori_data will serve as initial loaded data that will remain unchanged
ori_data = dict()
mod_data = dict()

def subjectCounter(i):
    return 'subject0{}'.format(i)

for i in range(1, 10):
    data_path = '..\\..\\OwnDataset\\BCICIV2a\\A{:02d}T.gdf'.format(i)
    save_path = '../../OwnDataset/BCICIV2a/processed\\'
    subj = subjectCounter(i)
    ori_data[subj] = Utils.load_data(data_path)
    # mod_data[subj] = Utils.del_annotations(ori_data[subj])
    # ori_data[subj].
    clist = [s for s in ori_data[subj].info.ch_names if 'EEG' in s]
    mod_data[subj] = Utils.select_channels(ori_data[subj], clist)
    x, y = Utils.epoch(mod_data[subj])

    if not os.path.exists(str(save_path) + "x_pd_" + str(i) + ".npy"):
        np.save(os.path.join(save_path, "x_pd_" + str(i)), x, allow_pickle=True)
    if not os.path.exists(str(save_path) + "y_pd_" + str(i) + ".npy"):
        np.save(os.path.join(save_path, "y_pd_" + str(i)), y, allow_pickle=True)

