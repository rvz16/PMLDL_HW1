**Solution of the PMLDL Assignment 1: Deployment (FastAPI + Streamlit + Docker)**

 Deployment of a demo model (Breast Cancer) as an API on FastAPI and a web application on Streamlit. Containers are launched via Docker Compose.

- `code/models/train_model.py` — training and saving the model to `models/model.joblib`
- `code/deployment/api` — FastAPI and the API Dockerfile
- `code/deployment/app` — Streamlit and the app Dockerfile
- `code/deployment/docker-compose.yml` — service composition
- `models/model.joblib` — serialized model (copied into the API image)

 Docker and Docker Compose are required.

```bash
docker compose -f code/deployment/docker-compose.yml up --build
```

- App: `http://localhost:8501`
- API (Swagger): `http://localhost:8000/docs`

 Stopping:
```bash
docker compose -f code/deployment/docker-compose.yml down
```

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r code/deployment/api/requirements.txt

python code/models/train_model.py
```

 After training, rebuild the containers so the model is included in the API image:
```bash
docker compose -f code/deployment/docker-compose.yml build --no-cache
docker compose -f code/deployment/docker-compose.yml up
```

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
        "data":[17.99,10.38,122.8,1001.0,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019.0,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]
      }'
```

- The model is not found in the API container: make sure `models/model.joblib` exists on the host before building the image, and rebuild with `--no-cache`.
- Local API run without Docker is not supported (paths in code target the container at `/app/models`). Use Docker Compose.
- Store large models via Git LFS:
  ```bash
  git lfs install
  git lfs track "*.joblib"
  git add .gitattributes
  git add models/model.joblib
  git commit -m "Track model with Git LFS"
  git push
  ```