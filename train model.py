# STEP 1: Import Libraries

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# STEP 2: Load Dataset

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)


# STEP 3: Select Features

df = df[
    ['Survived', 'Pclass', 'Sex', 'Age',
     'SibSp', 'Parch', 'Fare', 'Embarked']
].copy()


# STEP 4: Handle Missing Values

df['Age'] = df['Age'].fillna(df['Age'].median())

df['Fare'] = df['Fare'].fillna(df['Fare'].median())

df['Embarked'] = df['Embarked'].fillna(
    df['Embarked'].mode()[0]
)


# STEP 5: Convert Categorical Data

df = pd.get_dummies(
    df,
    columns=['Sex', 'Embarked'],
    drop_first=True,
    dtype=int
)


# STEP 6: Separate Features and Target

X = df.drop('Survived', axis=1)

y = df['Survived']


# STEP 7: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# STEP 8: Train Model

model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)


# STEP 9: Save Model

model_data = {
    'model': model,
    'features': list(X.columns)
}

joblib.dump(model_data, 'titanic_model.pkl')


print("Model Trained Successfully!")

print("Model Saved Successfully!")