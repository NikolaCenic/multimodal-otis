import torch
import os
basedir = '/opt/data/ukbb/projects/ecgs'

for f in os.listdir(basedir):
    if '_val_' in f:
        data = torch.load(os.path.join(basedir, f))
        print(f)
        print(len(data))
        try:
            print( data[0].shape)
        except:
            pass
            