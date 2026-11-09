from case102_example_helper import feasible
print('A initial claimed7:',feasible({'1':2,'2':2,'3':3,'4':3},{'1':0,'2':2,'3':2,'4':4},[('1','3'),('2','4')],[('1','2'),('3','4')]))
print('A initial feasible8:',feasible({'1':2,'2':2,'3':3,'4':3},{'1':0,'2':2,'3':2,'4':5},[('1','3'),('2','4')],[('1','2'),('3','4')]))
print('A final greedy20:',feasible({'1':10,'2':1,'3':10},{'1':0,'2':0,'3':10},[('2','3')],[('1','3')]))
print('A final claimed optimum11:',feasible({'1':10,'2':1,'3':10},{'1':0,'2':0,'3':1},[('2','3')],[('1','3')]))
print('A final exclusive-resource lower bound:',10+10)
