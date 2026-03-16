#!/usr/bin/env python3
"""Perceptron classifier."""
import argparse,json
def perceptron(X,y,lr=0.1,epochs=100):
    m=len(X[0]);w=[0.0]*m;b=0.0
    for _ in range(epochs):
        errors=0
        for i in range(len(X)):
            pred=1 if sum(w[j]*X[i][j] for j in range(m))+b>=0 else -1
            if pred!=y[i]:
                for j in range(m): w[j]+=lr*y[i]*X[i][j]
                b+=lr*y[i];errors+=1
        if errors==0: break
    return w,b
def main():
    p=argparse.ArgumentParser();p.add_argument("--demo",action="store_true")
    a=p.parse_args()
    if a.demo:
        X=[[0,0],[0,1],[1,0],[1,1]];y=[-1,-1,-1,1]
        w,b=perceptron(X,y)
        print(f"AND gate: w={[round(x,2) for x in w]}, b={round(b,2)}")
        for x,t in zip(X,y):
            pred=1 if sum(w[j]*x[j] for j in range(len(w)))+b>=0 else -1
            print(f"  {x} → {pred} (expected {t})")
if __name__=="__main__": main()
