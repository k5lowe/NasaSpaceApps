import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from xgboost import XGBClassifier
from sklearn.utils import resample
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import joblib




#---------------------  Prepare Data  --------------------#


path_to_csvfile = r'keplerdata.csv'

df = pd.read_csv(path_to_csvfile)
df = df.dropna(subset=["koi_depth", "koi_prad", "koi_teq", "koi_insol"])
df["koi_kepmag"].fillna(df["koi_kepmag"].mean(), inplace=True)



X = df.copy()
try:
    X = df.drop(["kepid", "kepoi_name", "kepler_name", "koi_pdisposition", 
                 "koi_score", "koi_tce_plnt_num", "koi_tce_delivname", 
                 "koi_impact", "koi_srad_err1", "koi_srad_err2", "koi_prad_err1", 
                 "koi_prad_err2", "koi_period_err1", "koi_period_err2", 
                 "koi_duration_err1", "koi_duration_err2", "koi_impact_err1",
                 "koi_impact_err2", "koi_time0bk", "koi_time0bk_err1", "koi_time0bk_err2",
                 "koi_depth_err1", "koi_depth_err2", "koi_teq_err1", "koi_teq_err2",
                 "koi_insol_err1", "koi_insol_err2", "koi_steff_err1", "koi_steff_err2",
                 "koi_slogg_err1", "koi_slogg_err2", "koi_disposition"], axis=1)
except:
    print("Error/Already dropped")


scaler = StandardScaler()
X = scaler.fit(X).transform(X)
y = df["koi_disposition"]


encoder = LabelEncoder()
y = encoder.fit_transform(y)


X_train,X_val,y_train,y_val = train_test_split(X,y,train_size=0.8,shuffle=True)



model = {}
accuracy = {}
precision = {}
recall = {}


model['logreg1'] = LogisticRegression(solver='lbfgs', max_iter=400)
model['xgboost'] = XGBClassifier()
model['randfor1'] = RandomForestClassifier()
model['randfor2'] = RandomForestClassifier(min_samples_split=2, max_depth=16,n_estimators=50)
model['randfor3'] = RandomForestClassifier(min_samples_split=2, max_depth=16,n_estimators=250)
model['randfor4'] = RandomForestClassifier(min_samples_split=2, max_depth=16,n_estimators=500)
# model['randfor5'] = RandomForestClassifier(min_samples_split=2, max_depth=20,n_estimators=500)
# model['randfor6'] = RandomForestClassifier(min_samples_split=2, max_depth=None, n_estimators=800)
model['dtree']   = DecisionTreeClassifier(max_depth=50)


for key in model.keys():
    model[key].fit(X_train, y_train)
    predictions1 = model[key].predict(X_val)
    accuracy[key] = accuracy_score(y_val, predictions1)
    precision[key] = precision_score(y_val, predictions1, average='weighted', zero_division=0)
    recall[key] = recall_score(y_val, predictions1, average='weighted', zero_division=0)

    print(key, classification_report(y_val,predictions1))

# joblib.dump(model['randfor6'], 'exoplanet_model.pkl')  # or whichever performed best
# joblib.dump(scaler, 'scaler.pkl')
# joblib.dump(encoder, 'encoder.pkl')

ls1 = range(50,801,50)
ls2 = []

# for depth in [10, 16, 20]:
# for trees in ls1:
#     model = RandomForestClassifier(
#         max_depth=16,
#         n_estimators=trees,
#         min_samples_split=2,
#         random_state=42
#     )
#     model.fit(X_train, y_train)
#     acc = model.score(X_val, y_val)
#     ls2.append(acc)
#     print(f"Depth={16}, Trees={trees}, Accuracy={acc:.4f}")

# print(ls1)
# print(ls2)