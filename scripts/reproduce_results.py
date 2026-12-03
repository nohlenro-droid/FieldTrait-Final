"""Recompute published metrics from archived predictions; no model loading or inference."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
TRAIT = ROOT / 'models/final/FieldTrait_final_test_export'
SPECIES = ROOT / 'results/species/final_test'
OUT = ROOT / 'data/processed/reproduction/metrics'
OUT.mkdir(parents=True, exist_ok=True)

def close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, err_msg=label)

def main():
    split_file = ROOT / 'data/splits/fieldtrait_split_v1.csv'
    split = pd.read_csv(split_file)
    assert split.id.is_unique
    assert split.groupby('trait_signature_group').split.nunique().max() == 1
    assert split.split.value_counts().to_dict() == {'train':44374,'validation':5537,'test':5578}
    assert split.trait_signature_group.nunique() == 19799
    print('Frozen trait split: no group overlap; counts verified.')
    t = pd.read_csv(TRAIT / 'final_test_predictions_v1.csv')
    ref = pd.read_csv(TRAIT / 'final_test_results_v1.csv')
    summary = json.loads((TRAIT / 'final_test_summary_v1.json').read_text())
    assert t.id.is_unique and set(t.id) == set(split.loc[split.split=='test','id'])
    rows = []
    for rec in ref.itertuples(index=False):
        k = rec.target
        y,p = t[k+'_true_std'], t[k+'_pred_std']
        yr,pr = t[k+'_true_raw'], t[k+'_pred_raw']
        base,mae = np.mean(np.abs(y)),mean_absolute_error(y,p)
        row = dict(target=k,trait=rec.trait,baseline_standardized_MAE=base,standardized_MAE=mae,
                   standardized_RMSE=np.sqrt(mean_squared_error(y,p)),standardized_R2=r2_score(y,p),
                   improvement_vs_baseline_percent=100*(base-mae)/base,raw_MAE=mean_absolute_error(yr,pr),
                   raw_RMSE=np.sqrt(mean_squared_error(yr,pr)),raw_R2=r2_score(yr,pr))
        for metric in list(row)[2:]: close(row[metric],getattr(rec,metric),k+' '+metric)
        rows.append(row)
    traits=pd.DataFrame(rows)
    traits.to_csv(OUT/'trait_metrics.csv',index=False)
    for key,col in [('test_baseline_mean_standardized_mae','baseline_standardized_MAE'),('test_model_mean_standardized_mae','standardized_MAE'),('test_mean_standardized_r2','standardized_R2')]: close(traits[col].mean(),summary[key],key)
    close(100*(traits.baseline_standardized_MAE.mean()-traits.standardized_MAE.mean())/traits.baseline_standardized_MAE.mean(), summary['test_improvement_vs_baseline_percent'], 'trait improvement')
    print('\nTRAIT TEST METRICS\n',traits.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('Mean standardized MAE:',traits.standardized_MAE.mean())
    print('Mean standardized R2:',traits.standardized_R2.mean())
    s = pd.read_csv(SPECIES/'species_final_test_predictions_v1.csv')
    r = json.loads((SPECIES/'species_final_test_summary_v1.json').read_text())
    y=s.true_species_id.to_numpy(); p=s.top1_species_id.to_numpy(); top5=s[[f'top{i}_species_id' for i in range(1,6)]].to_numpy()
    assert len(s)==r['test_images'] and set(s.split)=={'test'} and np.array_equal(p,s.pred_species_id)
    hit1=p==y; hit5=np.any(top5==y[:,None],axis=1)
    m=dict(test_top1_accuracy=accuracy_score(y,p),test_top5_accuracy=hit5.mean(),test_macro_recall=balanced_accuracy_score(y,p),test_macro_f1=f1_score(y,p,average='macro',zero_division=0),test_weighted_f1=f1_score(y,p,average='weighted',zero_division=0))
    for k,v in m.items():close(v,r[k],k)
    cl=pd.read_csv(SPECIES/'species_final_test_per_class_v1.csv')
    counts=s.assign(correct=hit1).groupby('true_species_id').correct.agg(['size','mean'])
    cl=cl.set_index('species_id'); close(cl.test_images,counts['size'].reindex(cl.index,fill_value=0),'species counts');close(cl.test_recall,counts['mean'].reindex(cl.index,fill_value=0),'per-class recall')
    tail=[]
    for group in ['<20','20-49','50-199','200-499','>=500']:
        c=cl[cl.frequency_group==group]; mask=np.isin(y,c.index)
        tail.append(dict(train_frequency_group=group,species_count=len(c),test_image_count=int(mask.sum()),top1_accuracy=hit1[mask].mean(),top5_accuracy=hit5[mask].mean(),macro_recall=counts['mean'].reindex(c.index,fill_value=0).mean()))
    tail=pd.DataFrame(tail); old=pd.read_csv(SPECIES/'species_final_test_long_tail_v1.csv')
    assert tail.train_frequency_group.tolist()==old.train_frequency_group.tolist()
    close(tail.iloc[:,1:].to_numpy(float),old.iloc[:,1:].to_numpy(float),'long tail')
    tail.to_csv(OUT/'species_long_tail.csv',index=False)
    (OUT/'species_metrics.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
    print('\nSPECIES TEST METRICS\n',json.dumps(m,indent=2))
    print(tail.to_string(index=False))
    print('\nAll archived metric checks passed. No training or test inference was performed.')

if __name__=='__main__':main()
