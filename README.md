---
title: "2.2 ML - Standardiser tes données"
description: "Comprends pourquoi et comment standardiser tes données avec StandardScaler avant d'entraîner un modèle de machine learning, en particulier un modèle à base de distances comme KNN."
show_toc: true
---

Tu as déjà croisé `StandardScaler` dans la ressource 1.4 ; voyons maintenant pourquoi c'est indispensable pour KNN. Dans la ressource 2.1, tu as vu que KNN calcule des distances, et que l'âge des passagers du Titanic (de 0 à 80) écrasait les autres variables : c'est exactement ce problème que la standardisation corrige.

## Objectifs

- Comprendre la standardisation (à ne pas confondre avec la normalisation min-max vue en 1.1)
- Améliorer tes modèles de machine learning grâce à la standardisation

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "2.1 ML - Classification avec KNN"](https://simplonco.github.io/data-2-1-ml-classification-avec-knn/)

## Pourquoi standardiser ?

**Commençons par un exemple**  
Nous avons quelques fruits (des tomates et des fraises), et nous connaissons leur taille et leur poids. Nous venons de recevoir 2 nouveaux fruits. Nous les mesurons, mais nous avons des doutes : est-ce que ce sont des tomates ou des fraises ?

Nous allons appliquer l'algorithme KNN, mais seulement avec nos yeux. Les deux nouveaux fruits semblent être équidistants des tomates et des fraises.

![](images/standardization-initial.png)

**Changement d'échelle**  
En réalité, ils ne sont pas vraiment à la même distance. Le graphique est trompeur car les échelles sont différentes. En vertical, les centimètres sont très espacés. En horizontal, les données sont espacées par dizaine.  
Si nous affichons ce graphique avec la même échelle sur les deux axes, notre graphique sera celui-ci :

![](images/standardization-same-scale.png)

Il semble que New\_fruit\_1 soit une tomate et New\_fruit\_2 une fraise, n'est-ce pas ?

**Changement d'unité**  
Mais que se passe-t-il si nous mesurons le poids en "once", l'unité britannique (1 gramme = 0,035274 oz), et la taille en millimètres ? Ce serait la même chose ?

![](images/standardization-oz-mm.png)

Maintenant, il semble que New\_fruit\_1 soit une fraise, et New\_fruit\_2 une tomate... pourtant mes fruits sont inchangés ! C'est juste un changement d'unité de mesure...

Oui, tu comprends pourquoi nous avons besoin d'une standardisation : pour avoir la même échelle pour chaque axe. Et pour chaque variable de l'algorithme de machine learning.

## La standardisation

Avec la standardisation, tes données ressemblent au graphique ci-dessous. L'échelle n'a pas d'unité. Pour obtenir cela, tu dois **transformer** tes données avec un **scaler**. Si nécessaire, tu pourras effectuer une transformation inverse, sans perte.

![](images/standardization-scaled.png)

Il y a beaucoup de scalers dans scikit-learn. StandardScaler est le plus utilisé : il transforme chacune de tes variables en "centrant" la moyenne à 0 et en "mettant à l'échelle" l'écart-type à 1 : c'est la **standardisation**.

Ne confonds pas avec la **normalisation** vue dans la ressource 1.1 : elle met chaque variable entre 0 et 1 (avec `MinMaxScaler`). Les deux mettent tes variables à une échelle comparable ; dans ce parcours, on utilise surtout `StandardScaler`.
{:.alert-info}

## Comment l'appliquer en Python ?

```python
# Imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df_fruits[['weight_g', 'size_cm']]
y = df_fruits['fruit']

X_train, X_test, y_train, y_test = train_test_split(X, y)

# Crée et entraîne un scaler
scaler = StandardScaler().fit(X_train)

# Ton scaler peut maintenant transformer tes données
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Ton scaler peut aussi faire la transformation inverse si besoin
X_train_new = scaler.inverse_transform(X_train_scaled)
```

Le scaler est entraîné (`fit`) uniquement sur `X_train`, puis il transforme `X_train` et `X_test` avec la même moyenne et le même écart-type. `X_train_new` contient de nouveau les valeurs d'origine de `X_train` (aux arrondis près).

## Ressources

**A propos de la distribution normale**

[https://www.khanacademy.org/math/probability/normal-distributions-a2](https://www.khanacademy.org/math/probability/normal-distributions-a2)
{:.alert-info}

**Documentation officielle sur scikit-learn**

[https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

## Challenge

Dans ce challenge, tu devras accomplir une nouvelle série de missions pour apprendre à standardiser tes données avant le machine learning.

Crée une copie [de ce notebook](https://colab.research.google.com/github/simplonco/data-2-2-ml-standardiser-tes-donnees/blob/main/challenge.ipynb) et relève le défi.

Tu trouveras aussi toutes les missions du notebook ci-dessous.

Commence par exécuter le code suivant :

```python
import pandas as pd
import seaborn as sns

url = "https://raw.githubusercontent.com/simplonco/data-2-2-ml-standardiser-tes-donnees/main/data/spotify.zip"
df_music = pd.read_csv(url)
df_zoom = df_music.loc[df_music.genre.isin(['Country', 'Classical']), ['genre', 'duration_ms', 'speechiness']].reset_index(drop = True)
df_zoom
```

Tu as maintenant un dataset de musiques Country et Classical, avec 2 variables numériques : la durée (`duration_ms`) et la proportion de paroles (`speechiness`). L'objectif est de prédire le genre à partir de ces variables numériques.

### Trace un nuage de points (scatterplot)

Trace un nuage de points (scatterplot) à partir de `df_zoom`, avec :

- `duration_ms` en abscisse (axe X) ;
- `speechiness` en ordonnée (axe Y) ;
- `genre` en couleur (`hue`).

### Classification

À partir de `df_zoom` :

- définis `X` (`duration_ms` et `speechiness`) ;
- définis `y` (`genre`) ;
- sépare tes données en jeux d'entraînement et de test, avec `random_state = 2` ;
- entraîne 3 algorithmes de classification : régression logistique, KNN et arbre de décision ;
- calcule l'accuracy score (taux de bonnes prédictions) de tes 3 modèles sur le jeu d'entraînement et sur le jeu de test.

Tu dois trouver ces accuracy scores sur le jeu de test :

- régression logistique : 0.65804
- KNN : 0.71272
- arbre de décision : environ 0.74 (le score varie légèrement d'une exécution à l'autre)

Ces scores ont été obtenus avec scikit-learn 1.6. Avec une autre version, tu peux obtenir des valeurs légèrement différentes, en particulier pour la régression logistique.
{:.alert-info}

L'arbre de décision semble meilleur, mais as-tu regardé l'overfitting ?

### Standardisation

- Entraîne (`fit`) ton scaler sur `X_train` ;
- transforme `X_train` et `X_test` avec ce scaler, pour obtenir `X_train_scaled` et `X_test_scaled` ;
- entraîne et évalue les 3 mêmes algorithmes de classification, mais avec `X_train_scaled` et `X_test_scaled`.

### Conclusion

- L'arbre de décision n'est pas sensible à la standardisation.
- La régression logistique et KNN obtiennent de meilleurs résultats après standardisation.

La standardisation est essentielle pour les algorithmes à base de distances (KNN, et K-means que tu verras en 3.1), utile pour les modèles linéaires, et sans effet sur les arbres de décision.

### Critères de réussite

- Toutes les missions sont réalisées

---

[Voir la solution](solution){:.alert-info}
