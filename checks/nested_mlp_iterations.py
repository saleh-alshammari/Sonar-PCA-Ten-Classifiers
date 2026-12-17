import sys,numpy as np,pandas as pd,warnings
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV,RepeatedStratifiedKFold,StratifiedKFold
warnings.filterwarnings("ignore")
hit=[0,0]
orig=MLPClassifier.fit
def fit(self,*a,**k):
    r=orig(self,*a,**k); hit[0]+=1; hit[1]+= int(self.n_iter_>=self.max_iter); return r
MLPClassifier.fit=fit
d=pd.read_csv("../data/sonar_data.csv")
X=d.iloc[:,:60].values.astype(float); y=LabelEncoder().fit_transform(d.iloc[:,60])
part=int(sys.argv[1])
outer=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=7).split(X,y))
grid=[{"reduce":["passthrough"]},{"reduce":[PCA(5),PCA(8),PCA(12),PCA(20)]}]
for g in grid: g.update({"model__hidden_layer_sizes":[(50,),(100,),(100,50)],"model__alpha":[1e-4,1e-3,1e-2,1e-1]})
for i,(tr,te) in enumerate(outer):
    if i%2!=part: continue
    p=Pipeline([("scale",StandardScaler()),("reduce","passthrough"),("model",MLPClassifier(max_iter=2000,random_state=42))])
    GridSearchCV(p,grid,cv=StratifiedKFold(5,shuffle=True,random_state=i),n_jobs=1).fit(X[tr],y[tr])
    print(i,hit,flush=True)
print('DONE',hit,flush=True)
