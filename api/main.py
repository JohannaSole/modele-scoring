# Importer les bibliothèques nécessaires
import os  # Pour interagir avec le système d'exploitation, comme les fichiers et répertoires
import joblib  # Pour charger et sauvegarder les modèles de machine learning
import pandas as pd  # Pour manipuler les données sous forme de DataFrame (structure de données utilisée pour le traitement de données)
from fastapi import FastAPI  # FastAPI est utilisé pour créer l'API Web
import datetime  # Pour travailler avec les dates et heures

# Chemins des fichiers et dossiers
base_dir = r"C:\Users\joan6\OneDrive\Bureau\Projets\Projet_7_Sole_Johanna"  # Définir le répertoire de base où se trouvent les fichiers
pipeline_path = os.path.join(base_dir, "mon_pipeline_lgbm_opti.joblib")  # Chemin complet du fichier du modèle LightGBM
optimal_threshold_path = os.path.join(base_dir, "optimal_threshold.joblib")  # Chemin complet du fichier contenant le seuil optimal

# Charger le pipeline et le seuil optimal
try:
    # Charger le pipeline (modèle)
    pipeline = joblib.load(pipeline_path)  # Charger le modèle enregistré dans le fichier .joblib
    print("Pipeline chargé avec succès!")  # Afficher un message si le modèle est chargé avec succès
    # Charger le seuil optimal
    optimal_threshold = joblib.load(optimal_threshold_path)  # Charger le seuil optimal à partir du fichier
    print("Seuil optimal chargé avec succès!")  # Afficher un message si le seuil optimal est chargé avec succès
except FileNotFoundError as e:
    print(f" Fichier introuvable : {e}")  # Afficher un message d'erreur si un fichier n'est pas trouvé
except Exception as e:
    print(f" Une erreur est survenue : {e}")  # Afficher un message d'erreur pour toute autre exception

# Vérification de la réussite du chargement
print("Pipeline et seuil optimal chargés avec succès!")  # Afficher un message indiquant que le pipeline et le seuil optimal ont été chargés


# Charger les données des clients
try:
    # Chemin des données des clients
    data_path = r"C:\Users\joan6\OneDrive\Bureau\Projets\Projet_7_Sole_Johanna\api_data.pkl"  # Définir le chemin complet vers le fichier de données des clients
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
@app.post("/predict/")  # Cette route est accessible via la méthode POST à l'URL "/predict/"
def predict(client_id: int):  # La fonction prend un paramètre client_id qui est un entier (ID du client)
    try:
        # Vérifier si les données des clients sont disponibles
        if clients_data is None:
            return {"error": "Données clients non disponibles"}  # Si les données sont absentes, retourner une erreur
        
        # Filtrer les données pour obtenir celles du client en fonction de son ID
        client_data = clients_data[clients_data['SK_ID_CURR'] == client_id]
        
        # Si les données du client sont vides (ID non trouvé), retourner une erreur
        if client_data.empty:
            return {"error": f"Client {client_id} introuvable"}  # Message d'erreur si l'ID du client est introuvable
        
        # Préparer les features pour la prédiction, en supprimant la colonne 'SK_ID_CURR' qui n'est pas nécessaire
        features = client_data.drop(columns=['SK_ID_CURR'])
        # Utiliser le pipeline pour prédire la probabilité que le client ait des difficultés de paiement
        proba = pipeline.predict_proba(features)[0][1]  # La probabilité du client d'appartenir à la classe 1 (difficultés de paiement)
        # Appliquer le seuil optimal pour décider si le client est à risque (classe 1) ou non (classe 0)
        classe_predite = 1 if proba >= optimal_threshold else 0
        # Calculer le risque en pourcentage (probabilité * 100)
        risque_pourcentage = proba * 100
        # Formater le résultat sous forme de chaîne de caractères pour l'affichage
        #resultat = f"Client numéro : {client_id}"
        #resultat += f"Il y a {risque_pourcentage:.1f}% de risques que le client ait des difficultés de paiement"
        #resultat += f"Classe après application du seuil optimisé ({optimal_threshold}): {classe_predite}"
        resultat = {
                    "Client numéro": client_id,
                    "risque_pourcentage": f"Il y a {risque_pourcentage:.1f}% de risques que le client ait des difficultés de paiement",
                    "classe": f"Classe après application du seuil optimisé ({optimal_threshold}): {classe_predite}"
                    }
        return resultat  # Retourner le résultat final de la prédiction sous forme de texte
        
    except Exception as e:
        return {"error": f"Erreur lors de la prédiction : {str(e)}"}  # En cas d'erreur, retourner un message d'erreur
