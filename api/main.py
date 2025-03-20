# Importer les bibliothèques nécessaires
import os  # Pour interagir avec le système d'exploitation, comme les fichiers et répertoires
import joblib  # Pour charger et sauvegarder les modèles de machine learning
import pandas as pd  # Pour manipuler les données sous forme de DataFrame (structure de données utilisée pour le traitement de données)
from fastapi import FastAPI  # FastAPI est utilisé pour créer l'API Web
import datetime  # Pour travailler avec les dates et heures 
import json

with open("model_features_config.json", "r") as f:
    model_config = json.load(f)

# Chemins des fichiers et dossiers
pipeline_path = os.path.join(os.path.dirname(__file__), "..", "mon_pipeline_lgbm_opti.joblib")
optimal_threshold_path = os.path.join(os.path.dirname(__file__), "..", "optimal_threshold.joblib")

# Charger le pipeline et le seuil optimal 
try:
    # Charger le pipeline (modèle)
    pipeline = joblib.load(pipeline_path)  # Charger le modèle enregistré dans le fichier .joblib
    print("Pipeline chargé avec succès!")  # Afficher un message si le modèle est chargé avec succès
    # Charger le seuil optimal
    optimal_threshold = joblib.load(optimal_threshold_path)  # Charger le seuil optimal à partir du fichier
    print("Seuil optimal chargé avec succès!")  # Afficher un message si le seuil optimal est chargé avec succès
except FileNotFoundError as e:
    print(f"Fichier introuvable : {e}")  # Afficher un message d'erreur si un fichier n'est pas trouvé
except Exception as e:
    print(f"Une erreur est survenue : {e}")  # Afficher un message d'erreur pour toute autre exception

# Charger les données des clients
try:
    # Chemin des données des clients
    data_path = os.path.join(os.path.dirname(__file__), "..", "api_data.pkl")
    clients_data = pd.read_pickle(data_path)  # Charger les données clients depuis le fichier pickle
    print("Données clients chargées avec succès!")  # Afficher un message si le chargement des données est réussi
    print(f"Chemin utilisé : {data_path}")  # Afficher le chemin utilisé pour charger les données (utile pour le débogage)
except Exception as e:
    print(f"ERREUR CRITIQUE : {str(e)}")  # Afficher un message d'erreur si une exception se produit lors du chargement des données
    clients_data = None  # Assigner None à clients_data si une erreur se produit
    raise  # Arrêter l'exécution du programme en cas d'erreur

# Créer l'application FastAPI
app = FastAPI()  # Initialise une instance de l'application FastAPI. Cela définit l'API à laquelle on va ajouter des routes.

# Route GET pour la racine de l'API
@app.get("/")  # Définit une route GET qui répond à l'URL racine ("/") de l'API.
def root():
    # Retourner un message d'accueil lorsqu'on accède à la racine de l'API
    return {"message": "Bienvenue sur l'API FastAPI avec modèle prédictif !"}  # Renvoie un dictionnaire avec un message d'accueil sous forme de réponse JSON.

# Route GET pour vérifier l'état du modèle
@app.get("/model-info")  # Cette route est accessible à l'URL "/model-info"
def get_model_info():
    # Retourner des informations sur l'état du modèle (chargé ou non)
    info = {
        # Vérifier si le pipeline (modèle) a été chargé correctement
        "model_loaded": pipeline is not None,  # Si le pipeline n'est pas None, cela signifie qu'il est chargé
        # Retourner la date et l'heure du chargement du modèle, ou "N/A" si le modèle n'est pas chargé
        "loaded_at": datetime.datetime.now().isoformat() if pipeline else "N/A"  # Si le modèle est chargé, afficher l'heure actuelle, sinon afficher "N/A"
    }
    return info  # Retourner le dictionnaire contenant les informations sur l'état du modèle

# Route POST pour faire des prédictions
@app.post("/predict/")
def predict(client_id: int):
    try:
        if clients_data is None:
            return {"error": "Données clients non disponibles"}
        
        client_data = clients_data[clients_data['SK_ID_CURR'] == client_id]
        
        if client_data.empty:
            return {"error": f"Client {client_id} introuvable"}
        
        # Utiliser uniquement les colonnes attendues par le modèle
        features = client_data[model_config["expected_features"]]
        
        # Vérification optionnelle pour s'assurer que les colonnes sont correctes
        assert features.columns.tolist() == model_config["expected_features"], \
            "Les colonnes ne correspondent pas aux attentes du modèle"
        
        proba = pipeline.predict_proba(features)[0][1]
        classe_predite = 1 if proba >= optimal_threshold else 0
        risque_pourcentage = proba * 100
        
        resultat = {
            "Client numéro": client_id,
            "risque_pourcentage": f"Il y a {risque_pourcentage:.1f}% de risques que le client ait des difficultés de paiement",
            "classe": f"Classe après application du seuil optimisé ({optimal_threshold}): {classe_predite}"
        }
        return resultat
        
    except Exception as e:
        return {"error": f"Erreur lors de la prédiction : {str(e)}"}
