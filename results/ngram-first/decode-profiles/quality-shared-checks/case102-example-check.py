# Standard-library independent feasibility checks of explicit schedules.
def feasible(d, starts, edges=(), conflicts=()):
 ends={j:starts[j]+v for j,v in d.items()}
 return (all(starts[v]>=ends[u] for u,v in edges)
  and all(ends[u]<=starts[v] or ends[v]<=starts[u] for u,v in conflicts)
  and all(sum(starts[j]<=t<ends[j] for j in d)<=2 for t in range(max(ends.values())))),max(ends.values())
print('A final greedy:',feasible({'1':4,'2':3,'3':3},{'1':0,'2':4,'3':7},[('2','3')],[('1','2')]))
print('A final optimum:',feasible({'1':4,'2':3,'3':3},{'1':3,'2':0,'3':3},[('2','3')],[('1','2')]))
print('B LPT claimed:',feasible({'1':2,'2':2,'3':3,'4':3},{'1':3,'2':5,'3':0,'4':0},conflicts=[('1','2'),('3','4')]))
print('B modified SPT claimed:',feasible({'1':10,'2':10,'3':1,'4':1},{'1':1,'2':11,'3':0,'4':0},conflicts=[('1','2'),('3','4')]))
print('B modified resource-aware SPT:',feasible({'1':10,'2':10,'3':1,'4':1},{'1':0,'2':10,'3':0,'4':1},conflicts=[('1','2'),('3','4')]))
print('Residual-bound counterexample: active duration10 job started0, other duration9 job finishes at t9; actual10; CP19, ML14, resource19')
