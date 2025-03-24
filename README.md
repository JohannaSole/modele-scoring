# Projet de Scoring Crédit pour Prêt à dépenser

## Description du projet
Ce projet vise à développer un outil de scoring crédit pour l'entreprise Prêt à dépenser. L'objectif est de calculer la probabilité qu'un client rembourse son crédit, puis de classifier la demande en crédit accordé ou refusé. Le projet utilise des sources de données variées et met en œuvre une approche MLOps de bout en bout.

## Objectifs principaux
1. Construire un modèle de scoring prédictif automatisé
2. Analyser les features importantes (globalement et localement)
3. Mettre en production le modèle via une API
4. Implémenter une approche MLOps complète

## Technologies utilisées
- Python
- FastAPI
- LightGBM
- Pandas
- MLflow
- Git & GitHub
- GitHub Actions
- Pytest
- Azure (pour l'hébergement cloud et les services associés)

## Installation et accès
Ce projet est déployé sur **Azure Cloud**.  
- **URL de l'application** : [https://projet-api-gnbtcwf7e9c0behp.westeurope-01.azurewebsites.net/docs](https://projet-api-gnbtcwf7e9c0behp.westeurope-01.azurewebsites.net/docs)  
- **Swagger** permet de tester les endpoints de l'API.

## Structure du projet

```plaintext
OpenclassroomProjet7/
│
├── .github/
│   └── workflows/
│       └── deploiement-automatique.yml  # Configuration pour le déploiement CI/CD 
│
├── api/
│   └── main.py  # Point d'entrée principal de l'API FastAPI
│
├── tests/
│   └── test_api.py  # Tests unitaires pour l'API
│
├── Sole_Johanna_2_notebook_modélisation_022025.ipynb  # Analyse exploratoire et entraînement du modèle
├── Sole_Johanna_5_notebook_test_API_022025.ipynb  # Test des prédictions via l'API
├── Sole_Johanna_5_analyse_data_drift.ipynb  # Analyse du data drift
│
├── api_data.pkl  # Données prétraitées pour l'API
├── model_features_config.json  # Configuration des features du modèle
├── mon_pipeline_lgbm_opti.joblib  # Modèle LightGBM optimisé
├── optimal_threshold.joblib  # Seuil optimal pour la classification
│
├── .dockerignore  # Fichiers à ignorer dans le build Docker
├── Dockerfile  # Instructions pour construire l'image Docker
├── requirements.txt  # Dépendances Python du projet
├── Sole_Johanna_4_Tableau_HTML_data_drift_evidently_022025.html # Rapport du data drift
└──.gitignore  # Fichier de configuration Git qui spécifie les fichiers et dossiers à ignorer
```

## Problèmes connus

### ⚠️ Warning lié à scikit-learn et LightGBM

Lors des tests ou de l'utilisation de l'API, le message suivant peut apparaître :  
`UserWarning: X does not have valid feature names, but LGBMClassifier was fitted with feature names`
### Explication :
Ce warning est généré par LightGBM lorsqu'il détecte que les noms des colonnes des données utilisées pour la prédiction ne correspondent pas exactement au format attendu. Après vérification approfondie via nos tests pytest :
- Les noms des colonnes des données passées au modèle sont corrects et correspondent à ceux attendus.
- L'ordre des colonnes est respecté et vérifié.
- Les types de données de chaque colonne ont été testés et sont conformes aux attentes du modèle.

#### Conclusion :
Malgré ces vérifications exhaustives, le warning persiste. Cependant, étant donné que tous nos tests de structure de données passent avec succès, ce warning semble être un faux positif, possiblement lié à la façon dont scikit-learn ou LightGBM gère les noms de colonnes en interne. Il est documenté ici pour référence.