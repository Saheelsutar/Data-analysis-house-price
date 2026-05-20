import os 
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit,cross_val_score
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy.stats import boxcox
from sklearn.tree import DecisionTreeRegressor

MODEL_FILE='model.pkl'
PIPELINE_FILE='pipeline.pkl'

def build_pipeline(num_attr,cat_attr):
    num_pipeline=Pipeline([
             ('scalar',StandardScaler())
    ])

    cat_pipeline=Pipeline([
        ('onehot',OneHotEncoder(handle_unknown='ignore'))
    ])

    full_pipeline=ColumnTransformer([
        ('num',num_pipeline,num_attr),
        ('cat',cat_pipeline,cat_attr)
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # 1.load the dataset
    df=pd.read_csv("Goa_real_estate.csv")

    # 2.split the dataset (80-20 ratio)
    df=df.dropna()# remove null values 
    df['price_category'],_ = boxcox(df['price'])
    df['price_category']=pd.cut(df['price_category'],bins=5,labels=[1,2,3,4,5])

    split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_idx,test_idx in split.split(df,df['price_category']):
        train_set=df.iloc[train_idx].drop('price_category',axis=1)
        test_set=df.iloc[test_idx].drop('price_category',axis=1)
    test_set.to_csv("input.csv",index=False)

    # 3.Segregate features and labels
    label=train_set['price']
    features=train_set.drop('price',axis=1)

    # 4.Normalise and one hot encoder (preprocessing of the train data)
    num_attributes=['sq_feet','latitude','longitude']
    cat_attributes=['Location','BHK']
    pipeline=build_pipeline(num_attributes,cat_attributes)
    df_preprocessed=pipeline.fit_transform(features)
    model=DecisionTreeRegressor()
    model.fit(df_preprocessed,label)
    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    print("Model is Saved!")
  
else:
     model=joblib.load(MODEL_FILE)
     pipeline=joblib.load(PIPELINE_FILE)
     input_data=pd.read_csv('input.csv')
     transformed_input=pipeline.transform(input_data)
     predictions=model.predict(transformed_input)
     input_data['model_output']=predictions
     input_data.to_csv("output.csv",index=False)
     print("Inference is complete, Result is saved in output.csv")