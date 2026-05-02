.PHONY: install format lint security test prepare train evaluate run-all ci clean

# 📦 1. Installation des dépendances
install:
	pip install -r requirements.txt

# 🧹 2. Vérification & Qualité du code (CI)
format:
	black model_pipeline.py main.py

lint:
	flake8 model_pipeline.py main.py --max-line-length=120 --ignore=E501,W503

security:
	bandit -r . -ll -q

test:
	pytest test_pipeline.py -v --tb=short

# 🤖 3. Étapes du pipeline ML
prepare:
	python main.py --stage prepare

train:
	python main.py --stage train

evaluate:
	python main.py --stage evaluate

run-all:
	python main.py --stage all

# 🔄 4. Pipeline CI/CD complet
ci: format lint security test run-all

# 🧼 Nettoyage des fichiers temporaires
clean:
	rm -f *.pkl
	rm -rf __pycache__ .pytest_cache .mypy_cache
	find . -name "*.pyc" -delete

# 🧪 MLflow - Suivi des expériences
mlflow-ui:
	@echo "🚀 Démarrage de l'interface MLflow sur http://0.0.0.0:5000"
	mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri file:./mlruns

mlflow-ui-db:
	@echo "🚀 MLflow avec backend SQLite (persistance)"
	mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

mlflow-serve:
	@echo "🚀 Servir le modèle enregistré via MLflow Model Serving"
	mlflow models serve -m runs:/$$(ls -t mlruns/*/runs | head -1)/artifacts/model -h 0.0.0.0 -p 5001

# Mettre à jour 'ci' pour inclure MLflow
ci: format lint security test run-all
	@echo "✅ Pipeline CI terminé."
	@echo "📊 Voir les résultats dans MLflow : make mlflow-ui"

# 📊 Monitoring avec Elasticsearch & Kibana
monitoring-up:
	@echo "🚀 Démarrage de la stack de monitoring..."
	docker-compose up -d
	@echo "⏳ Attente du démarrage d'Elasticsearch..."
	@sleep 30
	@echo "✅ Stack prête !"
	@echo "🔗 MLflow UI : http://localhost:5000"
	@echo "🔗 Kibana : http://localhost:5601"
	@echo "🔗 Elasticsearch API : http://localhost:9200"

monitoring-down:
	@echo "🛑 Arrêt de la stack de monitoring..."
	docker-compose down

monitoring-logs:
	docker-compose logs -f

monitoring-status:
	docker-compose ps
	curl -s http://localhost:9200/_cluster/health | python3 -m json.tool

# Mettre à jour 'ci' pour inclure le monitoring
ci: format lint security test run-all
	@echo "✅ Pipeline CI terminé."
	@echo "📊 Voir les résultats : make monitoring-up"

# ============================================
# GitHub Actions & CI/CD (Local Testing)
# ============================================

ci-local:
	@echo "🔄 Running CI pipeline locally..."
	make format lint security test
	@echo "✅ Local CI checks passed!"

ci-full: ci-local
	@echo "🐳 Building Docker image locally..."
	make docker-build
	@echo "✅ Full CI/CD pipeline completed locally!"

.PHONY: ci-local ci-full
