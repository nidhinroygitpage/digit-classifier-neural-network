import numpy as np
import random


class Neural_network:
    # initialisation: arr represents layer structure,alpha represents step size
    def __init__(self,arr,alpha):
        self.alpha = alpha
        self.w,self.b = list(),list()
        for i in range(len(arr)-1):
            self.w.append(np.random.randn(arr[i],arr[i+1])*np.sqrt(2.0/arr[i]))
            self.b.append(np.zeros((arr[i+1],1)))

    def relu(self,x):
        return np.maximum(0,x)

    def diff_relu(self,u,z):
        return u*(z>0)

    def softmax(self,z):
        z = np.exp(z - np.max(z))
        return z/np.sum(z)

    def softmax_derivative(self,y):
        return np.diag(y.flatten())-y@y.T

    def give_data(self,x,y):
        alpha = self.alpha
        w=self.w
        b=self.b
        n = y.size
        arr,narr=[x],[]
        for i in range(len(w)-1):
            x=w[i].T@x+b[i]
            narr.append(x.copy())
            x=self.relu(x)
            arr.append(x.copy())

        # Backpropogation
        c = w[-1]
        output = self.softmax(c.T@x+b[-1])
        t1= (2/n)*(y-output)
        t1=self.softmax_derivative(output)@t1
        grad=x@t1.T
        grad_b = np.sum(t1, axis=1, keepdims=True)
        temp = c@t1
        c+=alpha*grad
        b[-1] += alpha * grad_b
        
        for i in range(len(w)-2,-1,-1):
            temp=self.diff_relu(temp,narr[i])
            grad=arr[i]@temp.T
            grad_b = np.sum(temp, axis=1, keepdims=True)
            temp=w[i]@temp
            w[i]+=alpha*(grad)
            b[i] += alpha * grad_b

        return output

    def output(self,x):
        alpha = self.alpha
        w=self.w
        b=self.b
        arr,narr=[x],[]
        for i in range(len(w)-1):
            x=w[i].T@x+b[i]
            x=self.relu(x)
        c = w[-1]
        output = self.softmax(c.T@x+b[-1])
        return output
