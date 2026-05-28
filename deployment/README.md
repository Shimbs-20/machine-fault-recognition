# Deployment

This folder contains the FastAPI REST API and Docker configuration for serving the model.

## Files

| File | Purpose |
|------|---------|
| `main.py` | FastAPI application with `/predict` and `/predict_batch` endpoints |
| `Dockerfile` | Docker container definition |
| `requirements.txt` | Python dependencies for the API |

## Running with Docker

```bash
# 1. Make sure model_cpu.pkl is in this folder
cp ../model_cpu.pkl .

# 2. Build the image
docker build -t machine-fault-api .

# 3. Run the container
docker run -p 8000:8000 machine-fault-api

# 4. Test it
curl http://localhost:8000/health
```

## Running locally (without Docker)

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Place model_cpu.pkl in this folder
uvicorn main:app --reload --port 8000
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /` | GET | API info |
| `GET /health` | GET | Model status |
| `POST /predict` | POST | Single .wav prediction |
| `POST /predict_batch` | POST | Multiple .wav predictions |
| `GET /docs` | GET | Swagger UI |

## Notes

- `model_cpu.pkl` is the CPU-compatible version of the model (CUDA tensors converted to CPU)
- The Docker image uses CPU-only PyTorch to keep image size manageable (~2GB vs ~8GB for GPU)
- For GPU inference, change the Dockerfile to use `--index-url https://download.pytorch.org/whl/cu121`
