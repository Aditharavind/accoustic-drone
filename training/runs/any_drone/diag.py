from train_any import *
f = BinaryForest(OUT/'any.npz')
with np.load(BANK) as bank:
 folds=bank['folds']
for j in range(1,5):
 a = np.load(OUT/f'pairs_{j*1000}.npz')
 keep=[i for i,r in enumerate(json.loads(str(a['meta']))) if r['noise_id'] is not None and folds[r['noise_id']]==4]
 if not keep:continue
 x=a['x'][keep]
 for k in (0,1):
  p=f.predict_proba(x[:,k])[:,1]
  print('val',k,len(p),np.round(np.percentile(logit(p),[1,10,25,50,75,90,95,99]),2))
