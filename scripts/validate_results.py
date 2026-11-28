"""Validate integration result counts and create the comparison table."""
import json
import platform
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--eda-dir',type=Path,help='Optional fresh EDA tables for reconciliation')
args=parser.parse_args()
out=root/'results/integration'
padim=pd.read_csv(out/'padim/metrics.csv')
patchcore=pd.read_csv(out/'patchcore/patchcore_metrics.csv')
per_image=pd.read_csv(out/'patchcore/patchcore_per_image.csv')
assert len(per_image)==350 and not per_image.relative_path.duplicated().any()
expected={'bottle':83,'cable':150,'carpet':117}
assert per_image.groupby('category').size().to_dict()==expected
for category,group in per_image.groupby('category'):
    actual=roc_auc_score(group.image_label,group.image_score)
    stored=patchcore.set_index('category').loc[category,'image_auroc']
    assert np.isclose(actual,stored)
comparison=pd.concat([padim,patchcore],ignore_index=True)
assert comparison[['image_auroc','pixel_auroc','aupro']].apply(lambda c:c.between(0,1).all()).all()
comparison.to_csv(out/'comparison.csv',index=False)
eda=args.eda_dir if args.eda_dir is not None else root/'results'
for file in ['dataset_summary.csv','defect_summary.csv']:
    assert pd.read_csv(root/'results'/file).equals(pd.read_csv(eda/file))
quality=json.loads((eda/'data_quality.json').read_text(encoding='utf-8'))
assert quality['status']=='ok' and not quality['critical_issues'] and not quality['warnings']
manifest=json.loads((root/'artifacts/patchcore/training_manifest.json').read_text(encoding='utf-8'))
manifest.pop('data_root',None)
manifest['validation']={'eda_totals':quality['totals'],'test_counts':expected,
                        'shared_aupro':{'steps':300,'max_fpr':0.30,'endpoint':'linear interpolation'},
                        'python':platform.python_version(), 'normal_training_only':True}
(out/'verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(comparison.to_string(index=False))
print('PASS: dataset tables, test counts, AUROC reconciliation, metric bounds')
