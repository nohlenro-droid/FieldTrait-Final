from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150, 'savefig.dpi': 300, 'svg.fonttype': 'none'})

def save(fig, name):
    for ext in ('png','svg'):
        fig.savefig(root / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)

v = pd.read_csv(root / 'trait_validation.csv')
fig, ax = plt.subplots(figsize=(6.2, 3.0), layout='constrained')
bars=ax.barh(v['Model'],v['Mean standardized MAE'])
ax.invert_yaxis(); ax.set(xlabel='Mean standardized MAE (validation)', xlim=(0,.86)); ax.bar_label(bars,fmt='%.3f',padding=4); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
save(fig,'01_trait_model_comparison')

t = pd.read_csv(root / 'trait_test.csv')
fig, ax = plt.subplots(figsize=(6.2,3.3),layout='constrained')
y=range(len(t)); ax.barh([i-.18 for i in y],t['baseline_standardized_MAE'],height=.34,label='Constant baseline'); ax.barh([i+.18 for i in y],t['standardized_MAE'],height=.34,label='EfficientNet-B0'); ax.set_yticks(list(y),t['trait']); ax.invert_yaxis(); ax.set(xlim=(0,.88),xlabel='Standardized MAE (held-out test)'); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
save(fig,'02_trait_test_per_target')

h=pd.read_csv(root/'species_training.csv'); fig,ax=plt.subplots(figsize=(6.2,3.3),layout='constrained')
for col,label in [('val_top1','Top-1 accuracy'),('val_top5','Top-5 accuracy'),('val_macro_recall','Macro recall')]:
    ax.plot(h.full_epoch,100*h[col],marker='o',ms=3,label=label)
ax.axvline(8,linestyle='--',linewidth=1,label='Selected epoch 8'); ax.set(xlabel='Full fine-tuning epoch',ylabel='Validation metric (%)',xticks=range(1,11),ylim=(0,100)); ax.legend(frameon=False,loc='lower right',fontsize=8); ax.grid(alpha=.2)
save(fig,'03_species_validation_history')

l=pd.read_csv(root/'species_long_tail.csv'); fig,ax=plt.subplots(figsize=(6.2,3.3),layout='constrained')
b=ax.bar(l.train_frequency_group,100*l.top1_accuracy); ax.bar_label(b,labels=[f'{v*100:.1f}%\n(n={n} species)' for v,n in zip(l.top1_accuracy,l.species_count)],padding=3,fontsize=8); ax.set(xlabel='Training images per species',ylabel='Top-1 accuracy (held-out test, %)',ylim=(0,108)); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
save(fig,'04_species_long_tail')
