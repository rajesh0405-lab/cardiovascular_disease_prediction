import numpy as np,pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
def train_and_evaluate(Xtr,Xte,ytr,yte,seed=42):
 models={"Decision Tree":DecisionTreeClassifier(max_depth=6,random_state=seed,class_weight="balanced"),
 "Naive Bayes":GaussianNB(),"K-Nearest Neighbors":KNeighborsClassifier(n_neighbors=5),
 "Artificial Neural Network":MLPClassifier(hidden_layer_sizes=(64,32),max_iter=400,early_stopping=True,random_state=seed)}
 cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed); out={}
 for name,m in models.items():
  m.fit(Xtr,ytr); pred=m.predict(Xte); scores=cross_val_score(m,Xtr,ytr,cv=cv,scoring="f1")
  out[name]={"model":m,"metrics":{"Model":name,"Accuracy":accuracy_score(yte,pred),
  "Precision":precision_score(yte,pred,zero_division=0),"Recall":recall_score(yte,pred,zero_division=0),
  "F1-score":f1_score(yte,pred,zero_division=0),"CV F1 mean":scores.mean(),"CV F1 std":scores.std()},
  "confusion_matrix":confusion_matrix(yte,pred,labels=sorted(pd.Series(ytr).unique())),
  "report":classification_report(yte,pred,output_dict=True,zero_division=0)}
 return out
def get_feature_importance(result,names):
 m=result["model"]
 if hasattr(m,"feature_importances_"): vals=m.feature_importances_
 elif hasattr(m,"coefs_"): vals=np.mean(np.abs(m.coefs_[0]),axis=1)
 else: return None
 n=min(len(vals),len(names))
 return pd.DataFrame({"Feature":names[:n],"Importance":vals[:n]}).sort_values("Importance",ascending=False).reset_index(drop=True)
