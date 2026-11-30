import numpy as np
import random
import pickle
from neuralnetwork import Neural_network

''' For training: Use files as images_train.csv,labels_train.csv
    For testing: Use files as images_test.csv,labels_test.csv
    The csv file may have large no of lines - each line represents the pixel value
'''

def d(i,y):
    if i==y:
        return 1
    return 0


n1 = Neural_network([784,250,90,10],0.05)

for i in range(50):
    c=1
    with open("images_train.csv") as f:
        with open("labels_train.csv") as g:
            for line in f:
                line=line.rstrip()
                arr=line.split(",")
                arr=[int(x) for x in arr]
                x=np.array(arr).reshape(-1,1)/255
                z=int(g.readline().rstrip())
                y=[d(i,z) for i in range(10)]
                y=np.array(y).reshape(-1,1)
                temp=n1.give_data(x,y)
                if c%4000==0:
                    print(c,"out of 6ok done")
                c+=1

    c=0
    with open("images_test.csv") as f:
        with open("labels_test.csv") as g:
            for line in f:
                line=line.rstrip()
                arr=line.split(",")
                arr=[int(x) for x in arr]
                x=np.array(arr).reshape(-1,1)/255
                z=int(g.readline().rstrip())
                y=[d(i,z) for i in range(10)]
                y=np.array(y).reshape(-1,1)
                temp=n1.output(x)
                if np.argmax(temp)==z:
                    c+=1
    print(c,'out 10k ones are predicted')
    n1.alpha*=0.985
    print(n1.alpha,"is alpha.\n")
    if (i%9==1):
        with open("data.pkl", "wb") as f:
            pickle.dump(n1, f)
        print("stored")
            

n=input()
if n=='y':
    # save object to disk
    with open("data.pkl", "wb") as f:
        pickle.dump(n1, f)