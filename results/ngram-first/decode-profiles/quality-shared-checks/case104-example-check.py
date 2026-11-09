from case102_example_helper import feasible
print('A initial greedy7:',feasible({'1':3,'2':3,'3':2,'4':2},{'1':0,'2':3,'3':3,'4':5},[('1','3'),('2','4')],[('1','2'),('3','4')] ))
print('A corrected initial8:',feasible({'1':3,'2':3,'3':2,'4':2},{'1':0,'2':3,'3':3,'4':6},[('1','3'),('2','4')],[('1','2'),('3','4')] ))
print('A Correct Failure alternative7:',feasible({'A':3,'B':3,'C':1,'D':1},{'A':0,'B':3,'C':6,'D':6},[('A','C'),('B','D')],[('A','B'),('C','D')] ))
print('A final alternative14:',feasible({'1':2,'2':2,'3':2,'4':10},{'1':0,'2':2,'3':4,'4':4},[('1','3'),('2','4')],[('1','2'),('3','4')] ))
