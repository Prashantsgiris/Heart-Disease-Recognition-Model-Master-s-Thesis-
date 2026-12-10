# ===============================
# IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

# ML Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier,VotingClassifier

import joblib

# Deep Learning
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ===============================
# LOAD DATASET
# ===============================
data = pd.read_csv("C:/Users/girip/Downloads/dataset/heart_disease.csv")

# Remove unnecessary column
data = data.drop(columns=["num"])

# Remove duplicates
data = data.drop_duplicates()

# ===============================
# FEATURES AND TARGET
# ===============================
X = data.drop("target_binary",axis=1)
y = data["target_binary"]

# ===============================
# FEATURE SCALING
# ===============================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ===============================
# TRAIN TEST SPLIT
# ===============================
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42)

# ===============================
# LOGISTIC REGRESSION
# ===============================
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train,y_train)
pred_lr = lr.predict(X_test)
acc_lr = accuracy_score(y_test,pred_lr)

# ===============================
# SVM
# ===============================
svm = SVC(probability=True)
svm.fit(X_train,y_train)
pred_svm = svm.predict(X_test)
acc_svm = accuracy_score(y_test,pred_svm)

# ===============================
# KNN
# ===============================
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train,y_train)
pred_knn = knn.predict(X_test)
acc_knn = accuracy_score(y_test,pred_knn)

# ===============================
# DECISION TREE
# ===============================
dt = DecisionTreeClassifier(max_depth=5)
dt.fit(X_train,y_train)
pred_dt = dt.predict(X_test)
acc_dt = accuracy_score(y_test,pred_dt)

# ===============================
# RANDOM FOREST
# ===============================
rf = RandomForestClassifier(n_estimators=200,max_depth=6)
rf.fit(X_train,y_train)
pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test,pred_rf)

# ===============================
# GRADIENT BOOSTING
# ===============================
gb = GradientBoostingClassifier()
gb.fit(X_train,y_train)
pred_gb = gb.predict(X_test)
acc_gb = accuracy_score(y_test,pred_gb)

# ===============================
# HYBRID MODEL (VOTING)
# ===============================
hybrid = VotingClassifier(
    estimators=[
        ('lr',lr),
        ('rf',rf),
        ('gb',gb)
    ],
    voting='soft'
)

hybrid.fit(X_train,y_train)

pred_hybrid = hybrid.predict(X_test)
acc_hybrid = accuracy_score(y_test,pred_hybrid)

# ===============================
# DEEP LEARNING MODEL
# ===============================
dl_model = Sequential()

dl_model.add(Dense(16,input_dim=X_train.shape[1],activation='relu'))
dl_model.add(Dense(8,activation='relu'))
dl_model.add(Dense(1,activation='sigmoid'))

dl_model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

dl_model.fit(
    X_train,y_train,
    epochs=50,
    batch_size=10,
    verbose=0
)

_,acc_dl = dl_model.evaluate(X_test,y_test)

# ===============================
# RESULTS
# ===============================
results = pd.DataFrame({
"Model":[
"Logistic Regression",
"SVM",
"KNN",
"Decision Tree",
"Random Forest",
"Gradient Boost",
"Hybrid Voting",
"Deep Learning"
],
"Accuracy":[
acc_lr,
acc_svm,
acc_knn,
acc_dt,
acc_rf,
acc_gb,
acc_hybrid,
acc_dl
]
})

print(results)

# ===============================
# VISUALIZATION
# ===============================
plt.figure(figsize=(10,5))
sns.barplot(x="Model",y="Accuracy",data=results,palette='viridis')
plt.xticks(rotation=45)
plt.title("Model Accuracy Comparison")
plt.show()





# ===============================
# CONFUSION MATRIX
# ===============================
cm = confusion_matrix(y_test, pred_hybrid)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Hybrid Model")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()




from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import roc_curve, auc
# ===============================
# ROC CURVE
# ===============================
y_prob = hybrid.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label="ROC Curve (AUC = %0.2f)" % roc_auc)
plt.plot([0,1],[0,1],'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Hybrid Model")
plt.legend(loc="lower right")
plt.show()



# ===============================
# METRICS TABLE
# ===============================
from sklearn.metrics import precision_score, recall_score, f1_score

metrics = []

models = {
    "Logistic Regression": pred_lr,
    "SVM": pred_svm,
    "KNN": pred_knn,
    "Decision Tree": pred_dt,
    "Random Forest": pred_rf,
    "Gradient Boost": pred_gb,
    "Hybrid Voting": pred_hybrid
}

for name, pred in models.items():

    accuracy = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred)
    recall = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    metrics.append([name, accuracy, precision, recall, f1])


# Deep Learning Metrics
pred_dl = (dl_model.predict(X_test) > 0.5).astype("int32")

accuracy = accuracy_score(y_test, pred_dl)
precision = precision_score(y_test, pred_dl)
recall = recall_score(y_test, pred_dl)
f1 = f1_score(y_test, pred_dl)

metrics.append(["Deep Learning", accuracy, precision, recall, f1])


# Create DataFrame
metrics_table = pd.DataFrame(
    metrics,
    columns=["Model","Accuracy","Precision","Recall","F1 Score"]
)

print("\nModel Performance Metrics\n")
print(metrics_table)



# ===============================
# SAVE MODEL
# ===============================
joblib.dump(hybrid,"heart_model.pkl")
joblib.dump(scaler,"scaler.pkl")

print(data.columns)










#GUI
from tkinter import *
import joblib
from tkinter import messagebox


def show_entry_fields():
    try:
        # Get inputs
        p1 = int(e1.get())     # Age
        p2 = int(e2.get())     # Sex
        p3 = int(e3.get())     # Chest Pain
        p4 = int(e4.get())     # Trestbps
        p5 = int(e5.get())     # Cholesterol
        p6 = int(e6.get())     # FBS
        p7 = int(e7.get())     # Rest ECG
        p8 = int(e8.get())     # Thalach
        p9 = int(e9.get())     # Exang
        p10 = float(e10.get()) # Oldpeak
        p11 = int(e11.get())   # Slope
        p12 = int(e12.get())   # CA
        p13 = int(e13.get())   # Thal

        # Load model
        model = joblib.load('model_joblib_heart')

        # Prediction
        result = model.predict([[p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13]])

        # Show result
        if result[0] == 0:
            result_label.config(text="No Heart Disease", fg="green")
        else:
            result_label.config(text="Possibility of Heart Disease", fg="red")

    except Exception as e:
        messagebox.showerror("Error", "Please enter valid numeric values")


# Main window
master = Tk()
master.title("Heart Disease Prediction System")
master.geometry("450x650")
master.configure(bg="#f5f5f5")


# Title
Label(
    master,
    text="Heart Disease Prediction System",
    bg="black",
    fg="white",
    font=("Arial", 16, "bold"),
    pady=10
).grid(row=0, columnspan=2, sticky="we")


# Labels
labels = [
    "Age",
    "Sex (1 = Male, 0 = Female)",
    "Chest Pain Type",
    "Resting Blood Pressure",
    "Cholesterol",
    "Fasting Blood Sugar (1/0)",
    "Rest ECG",
    "Max Heart Rate (Thalach)",
    "Exercise Induced Angina (1/0)",
    "Oldpeak",
    "Slope",
    "CA",
    "Thal"
]


# Entry fields
entries = []


for i, text in enumerate(labels):
    Label(master, text=text, bg="#f5f5f5", anchor="w").grid(
        row=i+1, column=0, padx=10, pady=5, sticky="w"
    )

    entry = Entry(master, width=25)
    entry.grid(row=i+1, column=1, padx=10, pady=5)

    entries.append(entry)


# Assign entries
(e1, e2, e3, e4, e5, e6, e7,
 e8, e9, e10, e11, e12, e13) = entries


# Predict Button
Button(
    master,
    text="Predict",
    command=show_entry_fields,
    bg="#2196F3",
    fg="white",
    width=20,
    font=("Arial", 12, "bold")
).grid(row=15, columnspan=2, pady=20)


# Result Label
result_label = Label(
    master,
    text="",
    font=("Arial", 14, "bold"),
    bg="#f5f5f5"
)

result_label.grid(row=16, columnspan=2, pady=10)


# Run
master.mainloop()
















