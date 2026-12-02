from pathlib import Path
import pandas as pd,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt,zipfile,io,json,shutil
from sklearn.metrics import roc_curve,precision_recall_curve
out=Path('/mnt/data/Step3_Verified_Results');(out/'figures').mkdir(exist_ok=True);(out/'tables').mkdir(exist_ok=True)
z=zipfile.ZipFile('/mnt/data/new_corrected_results.zip');base='new_corrected_results/corrected_protocol_full_v1/';names=['RandomForest','XGBoost','RUSBoost'];summ=pd.read_csv(out/'corrected_all_models_50fold_summary.csv');tuning=pd.read_csv(out/'corrected_all_models_TUNING_ONLY_curves.csv')
colors=['#2563eb','#ea580c','#0f766e']
primary=summ[summ.cost_scenario=='20_1_2']
def save(name):plt.tight_layout();plt.savefig(out/'figures'/(name+'.pdf'),bbox_inches='tight');plt.savefig(out/'figures'/(name+'.png'),dpi=180,bbox_inches='tight');plt.close()
for col,label,filename in [('roc_auc','AUROC','heldout_auroc'),('pr_auc','AUPRC','heldout_auprc'),('ece','Expected calibration error','heldout_ece')]:
 fig,ax=plt.subplots(figsize=(6.8,4));vals=primary.groupby('model')[col].mean().reindex(names);ax.bar(names,vals.values,color=colors);ax.set_ylabel(label);ax.set_title('Held-out test: 50 overlapping folds');ax.set_ylim(0,max(vals)*1.16);ax.grid(axis='y',alpha=.2);save(filename)
fig,ax=plt.subplots(figsize=(7.2,4.3));x=np.arange(3);w=.34
for j,(c,lab) in enumerate([('conformal_coverage','Marginal'),('failure_class_coverage','Failure-class')]):
 v=primary.groupby('model')[c].mean().reindex(names).values;ax.bar(x+(j-.5)*w,v*100,width=w,label=lab)
ax.axhline(90,ls='--',c='gray',lw=1,label='Nominal 90%');ax.set_xticks(x,names);ax.set_ylabel('Coverage (%)');ax.set_title('Held-out conformal coverage');ax.legend();save('heldout_conformal_coverage')
fig,ax=plt.subplots(figsize=(7.3,4.5));scenario=['10_1_1','20_1_2','30_1_5'];x=np.arange(3)
for j,m in enumerate(names):
 v=summ[summ.model==m].groupby('cost_scenario').best_cost_per_sample.mean().reindex(scenario);ax.bar(x+(j-1)*.25,v,width=.25,label=m,color=colors[j])
ax.set_xticks(x,['(10, 1, 1)','(20, 1, 2)','(30, 1, 5)']);ax.set_xlabel('(C_FN, C_FP, C_DEF)');ax.set_ylabel('Mean held-out cost per sample');ax.legend();save('heldout_cost_scenarios')
fig,ax=plt.subplots(figsize=(7.3,4.5));q=tuning[tuning.cost_scenario=='20_1_2'].groupby(['model','tau'])[['coverage','retained_error']].mean().reset_index()
for i,m in enumerate(names):
 d=q[q.model==m];ax.plot(d.coverage,d.retained_error,label=m,color=colors[i]);
ax.set_xlabel('Retained fraction (policy tuning)');ax.set_ylabel('Error among retained predictions');ax.set_title('Policy-tuning risk–coverage, (C_FN,C_FP,C_DEF)=(20,1,2)');ax.legend();save('tuning_risk_coverage')
# foldwise test ROC PR curves: display mean of foldwise interpolated curves; do not pool overlapping predictions as independent
for typ in ['roc','pr']:
 fig,ax=plt.subplots(figsize=(6.5,5))
 for i,m in enumerate(names):
  h=pd.read_csv(io.BytesIO(z.read(base+m+'/heldout_predictions.csv')))
  grid=np.linspace(0,1,101);arr=[]
  for fold,d in h.groupby('fold_number'):
   if typ=='roc': x,y,_=roc_curve(d.y_true,d.p_failure)
   else:
    precision,recall,_=precision_recall_curve(d.y_true,d.p_failure);x,y=recall[::-1],precision[::-1]
   arr.append(np.interp(grid,x,y))
  ax.plot(grid,np.mean(arr,axis=0),label=m,color=colors[i])
 ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel('False-positive rate' if typ=='roc' else 'Recall');ax.set_ylabel('True-positive rate' if typ=='roc' else 'Precision');ax.set_title('Mean held-out foldwise '+('ROC' if typ=='roc' else 'PR')+' curve (50 overlapping folds)');ax.legend();save('heldout_'+typ+'_curves')
# reliability: equal-width bins, compute per fold then average; empty bins omitted, no confidence inference
fig,ax=plt.subplots(figsize=(6.5,5))
for i,m in enumerate(names):
 h=pd.read_csv(io.BytesIO(z.read(base+m+'/heldout_predictions.csv')));h['bin']=np.minimum((h.p_failure*10).astype(int),9);g=h.groupby(['fold_number','bin']).agg(p=('p_failure','mean'),obs=('y_true','mean'),n=('y_true','size')).reset_index();r=g.groupby('bin').apply(lambda d:pd.Series({'p':np.average(d.p,weights=d.n),'obs':np.average(d.obs,weights=d.n)}),include_groups=False);ax.plot(r.p,r.obs,'o-',label=m,color=colors[i])
ax.plot([0,1],[0,1],'--',c='gray');ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel('Mean predicted failure probability');ax.set_ylabel('Observed failure frequency');ax.set_title('Held-out reliability, 10 equal-width bins');ax.legend();save('heldout_reliability')
# per fold confusion with deferral counts, scenario primary; show descriptive counts only
rows=[]
for m in names:
 h=pd.read_csv(io.BytesIO(z.read(base+m+'/heldout_predictions.csv')),keep_default_na=False)
 for fold,d in h.groupby('fold_number'):
  retained=d[d.cp_size==1];defer=d[d.cp_size!=1];rows.append({'model':m,'fold_number':fold,'TN':int(((retained.y_true==0)&(retained.predicted_label==0)).sum()),'FP':int(((retained.y_true==0)&(retained.predicted_label==1)).sum()),'FN':int(((retained.y_true==1)&(retained.predicted_label==0)).sum()),'TP':int(((retained.y_true==1)&(retained.predicted_label==1)).sum()),'deferred_negative':int((defer.y_true==0).sum()),'deferred_positive':int((defer.y_true==1).sum())})
conf=pd.DataFrame(rows);conf.to_csv(out/'tables'/'heldout_selected_policy_confusion_by_fold.csv',index=False)
print('created figures',len(list((out/'figures').glob('*.pdf'))));print('confusion sample',conf.groupby('model').mean(numeric_only=True).round(2).to_string())
