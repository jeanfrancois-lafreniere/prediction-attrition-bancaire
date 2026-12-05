[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jeanfrancois-lafreniere/prediction-attrition-bancaire/blob/main/notebooks/Analyse_Churn_Bancaire_SCI1402.ipynb)](https://colab.research.google.com/github/jeanfrancois-lafreniere/prediction-attrition-bancaire/blob/main/notebooks/Analyse_Churn_Bancaire_SCI1402.ipynb)

# Prédiction de l'attrition bancaire (Customer Churn) — Python & Power BI

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-EB4034)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811?logo=powerbi&logoColor=black)

Projet d'intégration réalisé dans le cadre du **Certificat en science des données (SCI 1402)** à l'**Université TÉLUQ**. J'ai construit un modèle pour prédire quels clients risquent de quitter leur banque, et un tableau de bord Power BI pour aider les équipes à agir avant le départ.

---

## 1. Contexte et objectifs

Garder un client coûte beaucoup moins cher que d'en acquérir un nouveau. Avec un taux d'attrition de **20,38 %** (2 038 départs sur 10 000 clients), ce projet répond à trois besoins :

1. **Comprendre** qui sont les clients à risque, avec des tests statistiques.
2. **Prédire** la probabilité de départ de chaque client, avec des modèles d'apprentissage supervisé.
3. **Agir** grâce à un tableau de bord Power BI qui priorise les clients à contacter.

---

## 2. Structure du dépôt

```
prediction-attrition-bancaire/
│
├── notebooks/
│ └── Analyse_Churn_Bancaire_SCI1402.ipynb # Pipeline complet (EDA, tests statistiques, ML, exports CSV)
│
├── data/
│ ├── Customer-Churn-Records.csv # Jeu de données brut (10 000 clients)
│ ├── bank_churn_predictions_powerbi.csv # Prédictions sur le jeu de test (n = 2 000)
│ ├── comparaison_modeles_powerbi.csv # Métriques de validation croisée (k = 5)
│ └── importance_xgboost.csv # Importance des 16 variables explicatives
│
├── powerbi/
│ └── Dashboard_Churn_Bancaire.pbix # Tableau de bord interactif (3 pages)
│
├── images/
│ ├── page1_analyse_clients.png
│ ├── page2_performance_ml.png
│ └── page3_clients_a_risque.png
│
└── README.md
```



---

## 3. Méthodologie

- **Fuite de données évitée :** la variable `Complain` est presque parfaitement corrélée avec `Exited` (0,996) : 99,51 % des clients ayant une plainte sont partis, contre 0,05 % sinon. Je l'ai donc exclue de la modélisation, comme les identifiants (`RowNumber`, `CustomerId`, `Surname`).
- **Séparation stratifiée (80 / 20) :** 8 000 clients pour l'entraînement, 2 000 pour le test, avec le même taux d'attrition (~20,4 %) dans les deux groupes.
- **Tests statistiques :** khi-deux pour les variables catégorielles, tests t de Welch pour comparer les moyennes, ANOVA de Welch avec test post-hoc de Games-Howell pour comparer les pays.
- **Validation croisée stratifiée (k = 5) :** comparaison de 4 modèles — régression logistique, arbre de décision, forêt aléatoire et XGBoost — selon l'AUC, le F1 et le rappel.

---

## 4. Principaux résultats

### Ce que montrent les tests

- **L'Allemagne part beaucoup plus :** 32,44 % d'attrition, soit le double de la France (16,17 %) et de l'Espagne (16,67 %). Le solde moyen allemand (~119 730 $) est aussi presque le double de celui de la France (~62 093 $) et de l'Espagne (~61 818 $) : perdre un client allemand coûte donc plus cher.
- **L'activité et le nombre de produits comptent :** les clients inactifs partent plus (26,87 % contre 14,27 % pour les actifs). Avoir 2 produits protège : 7,60 % d'attrition contre 27,71 % avec un seul produit. Avec 3 ou 4 produits, le taux grimpe à plus de 82 % — mais ces groupes sont très petits, donc à interpréter avec prudence.
- **Les partants sont plus âgés et plus riches :** 44,84 ans en moyenne contre 37,41 ans, et un solde de 91 109 $ contre 72 743 $. Le type de carte, la possession d'une carte de crédit, le salaire estimé et l'ancienneté n'ont pas d'effet significatif.

### Performance des modèles (validation croisée, k = 5)

| Modèle | AUC | F1 | Rappel |
| --- | --- | --- | --- |
| **XGBoost** | **0,8633 ± 0,0081** | **0,5935 ± 0,0076** | **0,4843 ± 0,0116** |
| Random Forest | 0,8517 ± 0,0092 | 0,5712 ± 0,0174 | 0,4509 ± 0,0181 |
| Arbre de décision (max_depth=3) | 0,7955 ± 0,0094 | 0,4168 ± 0,0405 | 0,2826 ± 0,0380 |
| Régression logistique | 0,7644 ± 0,0060 | 0,3157 ± 0,0203 | 0,2149 ± 0,0171 |

### XGBoost sur le jeu de test (n = 2 000)

- **Variables les plus importantes :** nombre de produits (22,5 %), membre actif (19,4 %), âge (15,8 %) et Allemagne (10,8 %) — ensemble, 68,5 % de l'importance totale.
- **Matrice de confusion (seuil 0,50) :** 1 530 vrais négatifs, 62 faux positifs, 204 faux négatifs, 204 vrais positifs. Précision de 76,7 % (quand le modèle prédit un départ, il a raison plus de 3 fois sur 4) et rappel de 50,0 % (un partant sur deux est détecté).
- **Clients à risque :** 266 clients prédits à risque (probabilité ≥ 50 %), pour un encours total de 23 948 461 $ (solde moyen de 90 032 $, probabilité moyenne de 75,54 %). Répartition : 163 en risque critique (≥ 70 %), 103 en risque élevé (50–69 %), 196 en risque modéré (30–49 %) et 1 538 en risque faible (< 30 %).

---

## 5. Tableau de bord Power BI (3 pages)

Le fichier `Dashboard_Churn_Bancaire.pbix` utilise les prédictions du jeu de test (n = 2 000) :

1. **Page 1 — Analyse Clients :** indicateurs clés, comparaison par pays, effet du nombre de produits et du statut d'activité.
2. **Page 2 — Performance Modèles ML :** comparaison des 4 modèles, importance des variables et matrice de confusion.
3. **Page 3 — Clients à Risque :** encours total à risque (23 948 461 $), répartition par tranche de probabilité et liste d'intervention prioritaire, triée par solde décroissant.

![Analyse Clients](images/page1_analyse_clients.png)
![Performance Modèles ML](images/page2_performance_ml.png)
![Clients à Risque](images/page3_clients_a_risque.png)
---

## 6. Recommandations

1. **Contacter d'abord les 163 clients en risque critique** (probabilité ≥ 70 %), triés par solde — surtout les clients allemands inactifs de 40 à 60 ans, dont les soldes avoisinent 120 000 $.
2. **Proposer un 2e produit** aux clients en ayant un seul : le taux d'attrition passe de 27,71 % à 7,60 %. Vérifier aussi ce qui ne va pas chez les détenteurs de 3 ou 4 produits.
3. **Réagir dès qu'un client devient inactif** : relances automatisées quand `IsActiveMember` passe à 0.
4. **Baisser le seuil d'intervention à 0,30** pour les campagnes peu coûteuses, pour inclure les 196 clients en risque modéré (30–49 %) et rater moins de partants en France et en Espagne.

---

## 7. Technologies et auteur

- **Langage et bibliothèques :** Python (`pandas`, `numpy`, `scipy`, `pingouin`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`)
- **Business Intelligence :** Microsoft Power BI Desktop (Power Query, modélisation, mesures DAX)
- **Auteur :** Jean-François Lafrenière — Étudiant au Certificat en science des données, Université TÉLUQ
