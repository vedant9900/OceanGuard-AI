"""Evaluate bundled model on original validation patches; not an independent scene split."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import tifffile
from sklearn.metrics import classification_report,confusion_matrix
from oil_spill_pipeline import load_dataset_index,extract_patch,extract_patch_features,FEATURE_NAMES
root=Path(__file__).resolve().parent
_,val=load_dataset_index(root/'train/dataframe_train_dataset_256_90.csv',root/'train/dataframe_val_dataset_256_90.csv',str(root/'train/images'))
rows=[]; labels=[]; skipped=0
for path,g in val.groupby('real_path'):
    image=tifffile.imread(path)
    for _,r in g.iterrows():
        p=extract_patch(image,r.x,r.y)
        if p is None: skipped+=1; continue
        f=extract_patch_features(p).iloc[0]
        if not np.isfinite(f.to_numpy()).all(): skipped+=1; continue
        rows.append(f.to_dict()); labels.append(int(r['class']))
if not rows: raise RuntimeError('No valid validation patches')
m=joblib.load(root/'oil_spill_detector.pkl'); pred=m.predict(pd.DataFrame(rows)[FEATURE_NAMES]); result={'status':'evaluated','note':'Original validation patch split; scene independence not established. Not a new external validation.','samples':len(labels),'skipped':skipped,'report':classification_report(labels,pred,labels=[0,1],output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(labels,pred,labels=[0,1]).tolist()}; (root/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
