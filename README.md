# Classification de la qualité du vin

Projet de **Machine Learning 1** — EFREI, 2026-2027  
**Groupe :** Mathieu Dubust, Alban Pascal, Noah Delhi  
**Dépôt GitHub :** [github.com/albvnn/ml-projet-s7](https://github.com/albvnn/ml-projet-s7)

Prédire si un vin est **bon** (note ≥ 7/10) à partir de ses 11 mesures physico-chimiques et de son type (rouge/blanc), avec le jeu de données [Wine Quality (UCI)](https://archive.ics.uci.edu/dataset/186/wine+quality).

## Résultats

| Modèle (optimisé) | F1 CV 10×3 | ROC-AUC CV | F1 test (seuil ajusté) | ROC-AUC test |
|---|---|---|---|---|
| Random Forest (référence) | 0,564 | 0,849 | 0,593 | 0,869 |
| **SVM RBF (modèle retenu)** | **0,547** | **0,847** | **0,583** | **0,851** |
| Logistic Regression | 0,542 | 0,835 | 0,531 | 0,822 |
| Decision Tree | 0,518 | 0,797 | 0,488 | 0,791 |
| Naive Bayes | 0,498 | 0,781 | 0,476 | 0,767 |
| k-NN | 0,495 | 0,809 | 0,566 | 0,840 |

Modèle final : **SVM RBF** (C = 3, γ = 0,03, classes pondérées, seuil de décision 0,25), choisi pour son compromis biais/variance (écart train/validation de 0,02 contre 0,22 pour la Random Forest, à performance quasi égale). Sur le jeu de test : F1 = 0,583, rappel = 0,767, précision = 0,470, ROC-AUC = 0,851.

## Contenu

```
├── data/                         jeu de données UCI (rouge + blanc)
├── notebooks/projet_qualite_vin.ipynb   notebook complet (exécuté)
├── reports/
│   ├── Rapport_technique_qualite_vin.pdf    rapport technique
│   ├── rapport/rapport.tex       source LaTeX du rapport (tectonic rapport.tex)
│   ├── figures/                  figures générées par le notebook
│   └── resultats_*.csv           tableaux de résultats
├── src/
│   ├── wine_quality/             données, prétraitement, modèle final, prédiction
│   └── train.py                  entraîne et sauvegarde le modèle final
├── models/best_model.joblib      modèle final sauvegardé
├── app/                          application web Flask (formulaire + API JSON)
├── tests/                        tests unitaires pytest
├── Dockerfile
└── requirements*.txt
```

## Utilisation

```bash
pip install -r requirements-notebook.txt   # dépendances (notebook inclus)
python src/train.py                        # entraîne le modèle final -> models/best_model.joblib
python -m pytest                           # tests unitaires
python app/app.py                          # application web sur http://127.0.0.1:5000
```

Le notebook s'exécute depuis le dossier `notebooks/` (`jupyter notebook notebooks/projet_qualite_vin.ipynb`). Sur Google Colab, il télécharge automatiquement les données depuis l'UCI si le dossier `data/` est absent.

### API

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "type": "red", "fixed_acidity": 7.9, "volatile_acidity": 0.35, "citric_acid": 0.46,
  "residual_sugar": 3.6, "chlorides": 0.078, "free_sulfur_dioxide": 15,
  "total_sulfur_dioxide": 37, "density": 0.9973, "ph": 3.35, "sulphates": 0.86, "alcohol": 12.8}'
```

Réponse : `{"probability_good": ..., "prediction": 1, "label": "bon vin", "threshold": 0.25, "warnings": []}`

### Docker

```bash
docker build -t wine-quality .
docker run -p 5000:5000 wine-quality
```

L'image entraîne le modèle et exécute les tests pendant la construction, puis sert l'application avec gunicorn.

## Démarche

1. Chargement, statistiques descriptives, valeurs manquantes (aucune), doublons (1 177 supprimés), valeurs aberrantes (IQR, z-score)
2. Encodage du type, cible binaire (qualité ≥ 7), analyse du déséquilibre (19 % de bons vins)
3. Visualisations : histogrammes, boxplots, matrices de corrélation (Pearson, Spearman)
4. Sélection de variables : ANOVA, information mutuelle, VIF, RFECV, Lasso (L1), importances de forêt
5. Prétraitement en pipeline : écrêtage des extrêmes, log des variables asymétriques, standardisation
6. Modèles : Logistic Regression, k-NN, Decision Tree, Naive Bayes, SVM (+ Random Forest)
7. Évaluation : accuracy, précision, rappel, F1, matrices de confusion, ROC/AUC, courbes d'apprentissage
8. Optimisation : Grid Search et Random Search en validation croisée 5-fold, puis évaluation 10-fold × 3
9. Seuil de décision ajusté sur des prédictions hors-pli, interprétation (permutation, coefficients, arbre)

Référence : P. Cortez et al., *Modeling wine preferences by data mining from physicochemical properties*, Decision Support Systems, 2009.
