import streamlit as st, pandas as pd, matplotlib.pyplot as plt
from src.preprocessing import load_dataset, prepare_data, detect_target
from src.models import train_and_evaluate, get_feature_importance
st.set_page_config(page_title="Cardiovascular ML Comparison",page_icon="❤️",layout="wide")
st.title("❤️ Cardiovascular Disease — ML Model Comparison")
st.warning("Educational demonstration only, not a medical device. Do not use predictions for diagnosis, treatment, or health decisions. Consult a qualified healthcare professional for health concerns.")
up=st.sidebar.file_uploader("Upload CSV",type=["csv"])
target_in=st.sidebar.text_input("Target column","cardio")
test_size=st.sidebar.slider("Test size",.15,.4,.2,.05)
seed=st.sidebar.number_input("Random seed",1,9999,42)
try: df=load_dataset(up if up else "data/synthetic_demo_only.csv")
except Exception as e: st.error(str(e)); st.stop()
target=target_in.strip() or detect_target(df)
if target not in df: st.error(f"Target '{target}' not found. Columns: {list(df.columns)}"); st.stop()
c1,c2,c3=st.columns(3); c1.metric("Records",len(df)); c2.metric("Features",df.shape[1]-1); c3.metric("Target",target)
st.subheader("Dataset preview"); st.dataframe(df.head(20),use_container_width=True)
st.subheader("Missing values"); st.dataframe(df.isna().sum().rename("Missing"))
if st.button("Train and compare four models",type="primary"):
 try:
  Xtr,Xte,ytr,yte,prep,names=prepare_data(df,target,test_size,int(seed))
  with st.spinner("Training and cross-validating models..."): results=train_and_evaluate(Xtr,Xte,ytr,yte,int(seed))
  st.session_state["results"]=results; st.session_state["names"]=names
 except Exception as e: st.exception(e)
if "results" in st.session_state:
 results=st.session_state["results"]
 metrics=pd.DataFrame([v["metrics"] for v in results.values()]).set_index("Model")
 st.subheader("Performance comparison"); st.dataframe(metrics.style.format("{:.3f}"),use_container_width=True)
 st.bar_chart(metrics[["Accuracy","Precision","Recall","F1-score"]])
 st.caption("CV F1 is measured on training data; other metrics are measured on the held-out test set.")
 st.subheader("Confusion matrices")
 cols=st.columns(2)
 for i,(name,r) in enumerate(results.items()):
  with cols[i%2]:
   st.write(name); fig,ax=plt.subplots(); ax.imshow(r["confusion_matrix"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
   ax.set_xticks([0,1],["Class 0","Class 1"]); ax.set_yticks([0,1],["Class 0","Class 1"])
   for (y,x),v in __import__("numpy").ndenumerate(r["confusion_matrix"]): ax.text(x,y,str(v),ha="center",va="center")
   st.pyplot(fig)
 chosen=st.selectbox("Feature importance model",list(results))
 imp=get_feature_importance(results[chosen],st.session_state["names"])
 if imp is not None:
  st.subheader("Feature importance (model-based)")
  st.dataframe(imp,use_container_width=True); st.bar_chart(imp.set_index("Feature"))
 else: st.info("Feature importance is unavailable for this classifier.")
 st.download_button("Download metrics CSV",metrics.to_csv().encode(),"model_metrics.csv","text/csv")
 st.download_button("Download classification reports",pd.concat({k:pd.DataFrame(v["report"]).T for k,v in results.items()}).to_csv().encode(),"classification_reports.csv","text/csv")
st.caption("Scores depend on dataset quality and are not evidence of clinical validity.")
