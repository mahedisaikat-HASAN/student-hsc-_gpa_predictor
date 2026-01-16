import pandas as pd
import numpy as np
import pickle
#sklearn preprocessing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error

df=pd.read_csv(r"bangladesh_student_performance.csv")
print(df.head(5))

#drop date col
if 'date' in df.columns:
  df.drop( columns = ['date'], inplace=True )
# x,y defining
x = df.drop('hsc_result',axis=1)
y = df['hsc_result']
#cat and num feature
numeric_features = x.select_dtypes(include = ['int64','float64']).columns
categorical_features = x.select_dtypes(include = ['object']).columns

#for numerical features
num_transformer = Pipeline (
    steps = [
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)
#for categorical features
cat_transformer = Pipeline( steps = [
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
] )
#combine them
preprocessor = ColumnTransformer(
    transformers= [
        ('num',num_transformer,numeric_features),
        ('cat',cat_transformer,categorical_features)
    ]
    )
#train -test splitting
x_train,x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2 , random_state=42)

# model building
rf_model=RandomForestRegressor(
  n_estimators=200,
  min_samples_split=4,
  max_depth=10,
  random_state=42,
  n_jobs=-1
)
#rf final pipeline
rf_pipline=Pipeline([
  ("preprocess",preprocessor),
  ("model",rf_model)
])

#training 
rf_pipline.fit(x_train,y_train)

#prediction and evaluation
y_pred=rf_pipline.predict(x_test)

print(f"rmse: {np.sqrt(mean_squared_error(y_test,y_pred))}")
print(f"r2 score: {r2_score(y_test,y_pred)}")

#saving model
with open("student_rf_pipeline.pkl","wb") as file:
  pickle.dump(rf_pipline,file)



