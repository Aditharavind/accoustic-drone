"""Run the same architecture, seed and scenes with the physical ranking term disabled."""
import json
import torch
import train_physics as training

if __name__=='__main__':
    torch.set_num_threads(1)
    training.load()
    out=training.ROOT/'control'
    out.mkdir(exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        tasks=[pool.submit(training.fit,(s,w,0.),out) for s,w,_ in training.SETTINGS]
        controls=[task.result() for task in tasks]
    result=[]
    for cfg in (dict(networks=controls),json.loads((training.ROOT/'config.json').read_text())):
        import numpy as np
        from sklearn.metrics import roc_auc_score
        valid=training.valid.numpy()
        scores=training.Committee(cfg).evidence(valid[:,:,None,:],np.ones((*valid.shape[:2],1),bool))
        threshold=float(np.quantile(scores[:,0],.98))
        result.append(dict(auc=float(roc_auc_score(np.tile([0,1,1],len(scores)),scores.ravel())),
                           near_above_far=float((scores[:,2]>scores[:,1]).mean()),
                           near_hit=float((scores[:,2]>threshold).mean()),far_hit=float((scores[:,1]>threshold).mean())))
    (out/'comparison.json').write_text(json.dumps(dict(control=result[0],physics=result[1]),indent=2))
    print(result)
