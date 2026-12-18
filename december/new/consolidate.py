import csv,json,glob
rr=[json.load(open(p)) for p in sorted(glob.glob('*guard*.json'))]; cols=list(dict.fromkeys(k for r in rr for k in r))
with open('closed_loop_v3.csv','w') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rr)
json.dump(rr,open('closed_loop_v3.json','w'),indent=2)
