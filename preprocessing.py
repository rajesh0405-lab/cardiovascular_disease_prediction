import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
def load_dataset(source):
 df=pd.read_csv(source); df.columns=[str(c).strip() for c in df.columns]
 if df.empty: raise ValueError("CSV is empty.")
 return df
def detect_target(df):
 for c in ["cardio","target","heart_disease","HeartDisease","output","diagnosis"]:
  if c in df.columns: return c
 return df.columns[-1]
def prepare_data(df,target,test_size=.2,random_state=42):
 d=df.dropna(subset=[target]).copy(); y=d[target]
 if y.nunique()!=2: raise ValueError("This project expects a binary target (two classes).")
 X=d.drop(columns=[target]); X=X.drop(columns=[c for c in X if c.lower() in {"id","patient_id","record_id"}],errors="ignore")
 if X.empty: raise ValueError("No feature columns remain.")
 cat=X.select_dtypes(include=["object","category","bool"]).columns.tolist()
 num=[c for c in X if c not in cat]
 num_pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
 cat_pipe=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
 prep=ColumnTransformer([("num",num_pipe,num),("cat",cat_pipe,cat)])
 strat=y if y.value_counts().min()>=2 else None
 Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=strat)
 Xtr=prep.fit_transform(Xtr); Xte=prep.transform(Xte)
 return Xtr,Xte,ytr,yte,prep,list(prep.get_feature_names_out())
