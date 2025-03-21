import sys
import os
import json

# Ajouter le chemin du dossier parent (racine du projet) au sys.path
# Cela permet de pouvoir importer des modules situés dans le dossier parent du fichier courant
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient # Importer le TestClient de FastAPI pour effectuer des tests d'API
import pytest # Importer pytest pour gérer les tests
import pandas as pd # Importer pandas pour manipuler les données (comme les DataFrame)
from sklearn.pipeline import Pipeline # Importer la classe Pipeline de scikit-learn pour gérer les pipelines de modèles ML

# Importer les variables nécessaires depuis le fichier principal de l'API
from api.main import pipeline, optimal_threshold, clients_data, app 

# Charger la configuration du modèle
with open("model_features_config.json", "r") as f:
    model_config = json.load(f)

# Test sur le chargement du pipeline
def test_pipeline_loaded():
    """Vérifie que le pipeline est correctement chargé et est une instance de Pipeline."""
    assert pipeline is not None, "Le pipeline n'est pas chargé"
    assert isinstance(pipeline, Pipeline), "Le pipeline n'est pas une instance de Pipeline"

# Test sur le chargement du seuil optimal
def test_optimal_threshold_loaded():
    """Vérifie que le seuil optimal est bien chargé, qu'il est de type float et compris entre 0 et 1."""
    assert optimal_threshold is not None, "Le seuil optimal n'est pas chargé"
    assert isinstance(optimal_threshold, float), "Le seuil optimal n'est pas un float"
    assert 0 <= optimal_threshold <= 1, "Le seuil optimal n'est pas entre 0 et 1"

# Test sur le chargement des données clients
def test_clients_data_loaded():
    """Vérifie que les données clients sont chargées et sous forme de DataFrame pandas."""
    assert clients_data is not None, "Les données clients ne sont pas chargées"
    assert isinstance(clients_data, pd.DataFrame), "Les données clients ne sont pas un DataFrame"

# Test sur le contenu du fichier avec les données clients
def test_clients_data_not_empty():
    """Vérifie que le DataFrame des clients n'est pas vide et contient la colonne 'SK_ID_CURR'."""
    assert len(clients_data) > 0, "Le DataFrame des clients est vide"
    assert 'SK_ID_CURR' in clients_data.columns, "La colonne SK_ID_CURR est manquante dans les données clients"

# Test la configuration des colonnes
def test_clients_data_structure():
    """Vérifie que les données clients respectent la structure attendue (colonnes et types)."""
    expected_features = model_config["expected_features"] # Test sur le nom des colonnes
    expected_dtypes = model_config["expected_dtypes"] # Test sur le type des colonnes
    ignore_columns = model_config["ignore_columns"]

    # Filtrer les données clients en retirant les colonnes à ignorer
    api_data_filtered = clients_data.drop(columns=ignore_columns)

    # Vérifier que toutes les colonnes attendues sont présentes
    assert set(api_data_filtered.columns) == set(expected_features), \
        f"Différence dans les colonnes : {set(api_data_filtered.columns) ^ set(expected_features)}"

    # Vérifier que les types de colonnes correspondent aux attentes
    for feature in expected_features:
        actual_dtype = str(api_data_filtered[feature].dtype)
        expected_dtype = expected_dtypes[feature]
        assert actual_dtype == expected_dtype, \
            f"Type incorrect pour {feature}: {actual_dtype} au lieu de {expected_dtype}"

# Test de la route racine "/"
def test_root(client):
    """Test de la route racine '/' pour vérifier qu'elle renvoie le bon message."""
    response = client.get("/")  # Envoi d'une requête GET à la racine de l'API
    assert response.status_code == 200  # Vérifie que le statut de la réponse est bien 200 (OK)
    # Vérifie que le contenu de la réponse correspond au message attendu
    assert response.json() == {"message": "Bienvenue sur l'API FastAPI avec modèle prédictif !"}

# Test de la route "/model-info"
def test_model_info(client):
    """Test de la route '/model-info' pour vérifier que le modèle est bien chargé."""
    response = client.get("/model-info")  # Envoi d'une requête GET à la route "/model-info"
    assert response.status_code == 200  # Vérifie que le statut de la réponse est bien 200 (OK)
    json_data = response.json() # Récupère les données JSON de la réponse
    assert "model_loaded" in json_data  # Vérifie que la clé "model_loaded" existe dans la réponse
    assert "loaded_at" in json_data  # Vérifie que la clé "loaded_at" existe dans la réponse

# Fixture pour créer un client de test pour l'API
@pytest.fixture
def client():
    """Fixture pytest pour créer un client de test FastAPI."""
    return TestClient(app)  # Création du client de test

# Test de la route "/predict/" avec un ID client valide
def test_predict_valid_client(client):
    """Test de la route '/predict/' avec un ID client valide."""
    client_id = 184642  # ID client existant dans nos données
    # Envoi une requête POST à la route "/predict/" avec un client_id valide
    response = client.post(f"/predict/?client_id={client_id}")
    # Vérifie que le statut de la réponse est 200 (OK), indiquant que la requête a réussi
    assert response.status_code == 200
    # Vérifie si la réponse contient le texte "Client numéro", ce qui indique que la prédiction a été effectuée pour ce client
    assert "Client numéro" in response.text  # Vérifie si la réponse contient "Client numéro"

# Test de la route "/predict/" avec un ID client inexistant
def test_predict_invalid_client(client):
    """Test de la route '/predict/' avec un ID client inexistant."""
    client_id = 999999  # Un ID qui n'existe pas
    response = client.post(f"/predict/?client_id={client_id}")
    assert response.status_code == 200
    assert "Client 999999 introuvable" in response.text
