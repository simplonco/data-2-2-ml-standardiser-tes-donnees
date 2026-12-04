---
title: "2.2 ML - Standardiser tes données - Solution"
description: "Comprends pourquoi et comment standardiser tes données avec StandardScaler avant d'entraîner un modèle de machine learning, en particulier un modèle à base de distances comme KNN."
show_toc: true
parent: "2.2 ML - Standardiser tes données"
---

Voici une solution pour chaque exercice du [notebook du challenge](https://colab.research.google.com/github/simplonco/data-2-2-ml-standardiser-tes-donnees/blob/main/challenge.ipynb). Ce n'est pas la seule possible : si tu obtiens les mêmes scores, ton code est tout aussi valable !

```python
import pandas as pd
import seaborn as sns

url = "https://raw.githubusercontent.com/simplonco/data-2-2-ml-standardiser-tes-donnees/main/data/spotify.zip"
df_music = pd.read_csv(url)
df_zoom = df_music.loc[df_music.genre.isin(['Country', 'Classical']), ['genre', 'duration_ms', 'speechiness']].reset_index(drop = True)
print(df_zoom.shape)
# (17920, 3)
```

## Trace un nuage de points (scatterplot)

> Trace un nuage de points (scatterplot) à partir de `df_zoom`, avec `duration_ms` en abscisse (axe X), `speechiness` en ordonnée (axe Y) et `genre` en couleur (`hue`).

```python
sns.scatterplot(data=df_zoom, x='duration_ms', y='speechiness', hue='genre')
```

Observe les axes : `duration_ms` se compte en centaines de milliers, `speechiness` est comprise entre 0 et 1. Pour un algorithme qui calcule des distances, comme KNN, la durée va écraser complètement la proportion de paroles.

## Classification

> Définis `X` et `y`, sépare tes données avec `random_state = 2`, puis entraîne 3 algorithmes de classification (régression logistique, KNN et arbre de décision) et calcule leur accuracy score sur le jeu d'entraînement et sur le jeu de test.

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

X = df_zoom[['duration_ms', 'speechiness']]
y = df_zoom['genre']

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 2)

# Régression logistique
model_log = LogisticRegression().fit(X_train, y_train)
print("Régression logistique - entraînement :", round(model_log.score(X_train, y_train), 5))
print("Régression logistique - test         :", round(model_log.score(X_test, y_test), 5))
# Régression logistique - entraînement : 0.65446
# Régression logistique - test         : 0.65804

# KNN
modelKNN = KNeighborsClassifier().fit(X_train, y_train)
print("KNN - entraînement :", round(modelKNN.score(X_train, y_train), 5))
print("KNN - test         :", round(modelKNN.score(X_test, y_test), 5))
# KNN - entraînement : 0.79799
# KNN - test         : 0.71272

# Arbre de décision
modelDTC = DecisionTreeClassifier().fit(X_train, y_train)
print("Arbre de décision - entraînement :", round(modelDTC.score(X_train, y_train), 5))
print("Arbre de décision - test         :", round(modelDTC.score(X_test, y_test), 5))
# Arbre de décision - entraînement : 0.99978
# Arbre de décision - test         : environ 0.74 (ce score varie légèrement d'une exécution à l'autre)
```

Le score de l'arbre de décision varie un peu d'une exécution à l'autre : à chaque nœud, l'arbre tire au hasard l'ordre dans lequel il examine les variables. Ajoute `random_state=0` à `DecisionTreeClassifier()` si tu veux un résultat reproductible.

L'arbre de décision a le meilleur score sur le jeu de test, mais il est en **surapprentissage** (overfitting) : presque 100 % sur le jeu d'entraînement, contre environ 74 % sur le jeu de test.

## Standardisation

> Entraîne (`fit`) ton scaler sur `X_train`, transforme `X_train` et `X_test` pour obtenir `X_train_scaled` et `X_test_scaled`, puis entraîne et évalue les 3 mêmes algorithmes de classification.

```python
from sklearn.preprocessing import StandardScaler

# Entraîne (fit) ton scaler sur X_train
scaler = StandardScaler().fit(X_train)

# Transforme X_train et X_test avec ce scaler
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Régression logistique
model_log = LogisticRegression().fit(X_train_scaled, y_train)
print("Régression logistique - entraînement :", round(model_log.score(X_train_scaled, y_train), 5))
print("Régression logistique - test         :", round(model_log.score(X_test_scaled, y_test), 5))
# Régression logistique - entraînement : 0.65781
# Régression logistique - test         : 0.66696

# KNN
modelKNN = KNeighborsClassifier().fit(X_train_scaled, y_train)
print("KNN - entraînement :", round(modelKNN.score(X_train_scaled, y_train), 5))
print("KNN - test         :", round(modelKNN.score(X_test_scaled, y_test), 5))
# KNN - entraînement : 0.83646
# KNN - test         : 0.77433

# Arbre de décision
modelDTC = DecisionTreeClassifier().fit(X_train_scaled, y_train)
print("Arbre de décision - entraînement :", round(modelDTC.score(X_train_scaled, y_train), 5))
print("Arbre de décision - test         :", round(modelDTC.score(X_test_scaled, y_test), 5))
# Arbre de décision - entraînement : 0.99978
# Arbre de décision - test         : environ 0.74
```

Le scaler est entraîné uniquement sur `X_train` : le jeu de test doit rester inconnu du modèle, y compris pour calculer la moyenne et l'écart-type.

## Conclusion

| Modèle | Test sans standardisation | Test avec standardisation |
|--------|---------------------------|---------------------------|
| Régression logistique | 0.658 | 0.667 |
| KNN | 0.713 | 0.774 |
| Arbre de décision | ≈ 0.74 | ≈ 0.74 |

- L'arbre de décision n'est pas sensible à la standardisation : il compare chaque variable à un seuil, une variable à la fois, donc l'échelle ne change rien.
- KNN progresse nettement : il calcule des distances, et sans standardisation la durée écrase la proportion de paroles.
- La régression logistique progresse aussi, plus modestement : son algorithme d'optimisation trouve plus facilement les bons coefficients quand les variables ont des échelles comparables.

Avec d'anciennes versions de scikit-learn, la régression logistique sans standardisation n'arrivait pas à apprendre et prédisait toujours `Classical` (score de 0.50982, la proportion de `Classical` dans le jeu de test). Les scores ci-dessus ont été obtenus avec scikit-learn 1.6.
