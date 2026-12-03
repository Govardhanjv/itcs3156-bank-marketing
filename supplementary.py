"""Post-evaluation descriptive diagnostics; does not change any model or threshold."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix, ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve

def main():
    out=Path('results'); summary=json.loads((out/'summary.json').read_text())
    train_rate=summary['splits']['train']['positive_rate']
    lr=pd.read_csv(out/'LR_predictions.csv'); rf=pd.read_csv(out/'RF_predictions.csv')
    y=lr.actual.to_numpy(); assert np.array_equal(y,rf.actual)
    rows=[]
    for name,pred in [('Always no',np.zeros(len(y))),('Always yes',np.ones(len(y)))]:
        rows.append(dict(model=name,accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),F1=f1_score(y,pred)))
    pd.DataFrame(rows).to_csv(out/'dummy_baselines.csv',index=False)
    calibration=[]
    fig,axs=plt.subplots(1,2,figsize=(10,4.1))
    metrics=pd.read_csv(out/'test_metrics.csv')
    for ax,(key,df) in zip(axs,[('LR',lr),('RF',rf)]):
        m=metrics[metrics.model.str.startswith(key)&metrics.rule.eq('validation F1')].iloc[0]
        ConfusionMatrixDisplay(confusion_matrix(y,df.probability>=m.threshold),display_labels=['No','Yes']).plot(ax=ax,colorbar=False,cmap='Blues',values_format='d')
        ax.set_title(f'{m.model}; threshold {m.threshold:.3f}')
        calibration.append(dict(model=m.model,mean_probability=df.probability.mean(),actual_rate=y.mean(),Brier=brier_score_loss(y,df.probability)))
    fig.tight_layout();fig.savefig(out/'confusion.png',dpi=180);plt.close(fig)
    calibration.append(dict(model='Constant training prevalence',mean_probability=train_rate,actual_rate=y.mean(),Brier=brier_score_loss(y,np.full(len(y),train_rate))))
    pd.DataFrame(calibration).to_csv(out/'calibration_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.5,4.3))
    for key,df in [('Logistic regression',lr),('Random forest',rf)]:
        actual,pred=calibration_curve(y,df.probability,n_bins=8,strategy='quantile');ax.plot(pred,actual,marker='o',label=key)
    ax.plot([0,1],[0,1],color='gray',ls='--',label='Perfect calibration')
    ax.set(xlabel='Mean predicted probability in quantile bin',ylabel='Observed subscription fraction',xlim=(0,1),ylim=(0,1),title='Descriptive test calibration')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'calibration.png',dpi=180);plt.close(fig)
    d=pd.read_csv('data/bank-full.csv',sep=';')
    d.select_dtypes('number').describe().T.to_csv(out/'numeric_summary.csv')
    d.eq('unknown').sum().rename('unknown_count').to_csv(out/'unknown_counts.csv')
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(calibration).to_string(index=False))
if __name__=='__main__':main()
