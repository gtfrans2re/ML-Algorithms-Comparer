from imblearn.under_sampling import RandomUnderSampler
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier



# Charger les fichiers
data = pd.read_csv('./Outputs/caracteristiques.csv')

print(data.head())

# Définir les caractéristiques et l'étiquette
X = data.drop(columns=['Classe'])
y = data['Classe']

# Calculer le nombre de pollueurs à conserver
under_sampler = RandomUnderSampler(sampling_strategy={1 : int(len(data[data['Classe'] == 0]) * 0.05)})
X_res, y_res = under_sampler.fit_resample(X, y)

# Créer un nouveau dataframe
nouveau_df = pd.DataFrame(X_res, columns=data.columns[:-1])
nouveau_df['Classe'] = y_res

print(nouveau_df['Classe'].value_counts())

X = nouveau_df.drop(columns=['Classe'])
y = nouveau_df['Classe']

# Séparation des jeux de données
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y ,random_state=42)

# Normalisation des données de test et d'entraînement
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)


# Initialiser le modèle d'arbre de décision
clf = DecisionTreeClassifier(random_state=42)

# Entraîner le modèle
clf.fit(X_train_scaled, y_train)

# Prédire les labels pour l'ensemble de test
y_pred = clf.predict(X_test_scaled)

# Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

print('Classification Report:')
print(classification_report(y_test, y_pred))

# Calculer l'AUC
auc = roc_auc_score(y_test, y_pred)
print(f'AUC: {auc:.2f}')

print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))

# Calculer la courbe ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred)

# Visualiser la courbe ROC
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()



# Initialiser le modèle d'arbre de décision
base_estimator = DecisionTreeClassifier(random_state=42)

# Initialiser le modèle de Bagging avec l'arbre de décision comme estimateur de base
bagging_clf = BaggingClassifier(estimator=base_estimator, n_estimators=50, random_state=42)

# Entraîner le modèle
bagging_clf.fit(X_train_scaled, y_train)

# Prédire les labels pour l'ensemble de test
y_pred = bagging_clf.predict(X_test_scaled)

# Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

print('Classification Report:')
print(classification_report(y_test, y_pred))

# Calculer l'AUC
auc = roc_auc_score(y_test, y_pred)
print(f'AUC: {auc:.2f}')

print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))

# Calculer la courbe ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred)

# Visualiser la courbe ROC
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()



# Initialiser le modèle d'arbre de décision
base_estimator = DecisionTreeClassifier(random_state=42)

# Initialiser le modèle AdaBoost avec l'arbre de décision comme estimateur de base
ada_clf = AdaBoostClassifier(estimator=base_estimator, n_estimators=50, random_state=42)

# Entraîner le modèle
ada_clf.fit(X_train_scaled, y_train)

# Prédire les labels pour l'ensemble de test
y_pred = ada_clf.predict(X_test_scaled)

# Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

print('Classification Report:')
print(classification_report(y_test, y_pred))

# Calculer l'AUC
auc = roc_auc_score(y_test, y_pred)
print(f'AUC: {auc:.2f}')

print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))

# Calculer la courbe ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred)

# Visualiser la courbe ROC
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()





# Initialiser le modèle Gradient Boosting
gboost_clf = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# Entraîner le modèle
gboost_clf.fit(X_train_scaled, y_train)

# Prédire les labels pour l'ensemble de test
y_pred = gboost_clf.predict(X_test_scaled)

# Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

print('Classification Report:')
print(classification_report(y_test, y_pred))

# Calculer l'AUC
auc = roc_auc_score(y_test, y_pred)
print(f'AUC: {auc:.2f}')

print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))

# Calculer la courbe ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred)

# Visualiser la courbe ROC
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()





# Initialiser le modèle Random Forest
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)

# Entraîner le modèle
rf_clf.fit(X_train_scaled, y_train)

# Prédire les labels pour l'ensemble de test
y_pred = rf_clf.predict(X_test_scaled)

# Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

print('Classification Report:')
print(classification_report(y_test, y_pred))

# Calculer l'AUC
auc = roc_auc_score(y_test, y_pred)
print(f'AUC: {auc:.2f}')

print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))

# Calculer la courbe ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred)

# Visualiser la courbe ROC
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()






# Initialiser le modèle bayésien naïf
nb_clf = GaussianNB()

# Entraîner le modèle
nb_clf.fit(X_train_scaled, y_train)

# Prédire les labels pour l'ensemble de test
y_pred = nb_clf.predict(X_test_scaled)

# Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

print('Classification Report:')
print(classification_report(y_test, y_pred))

# Calculer l'AUC
auc = roc_auc_score(y_test, y_pred)
print(f'AUC: {auc:.2f}')

print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))

# Calculer la courbe ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred)

# Visualiser la courbe ROC
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()
