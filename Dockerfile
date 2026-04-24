# Image de base Python
FROM python:3.10-slim

# Définir le répertoire de travail
WORKDIR /app

# Copier tout le projet dans le conteneur
COPY . /app

# Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Exposer un port si ton projet lance un serveur (ex: Flask)
EXPOSE 5000

# Commande par défaut pour lancer ton projet
CMD ["python", "main.py"]
