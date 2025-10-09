# ml-systems-starter

**What this shows (90s skim)**
- Training: AMP, deterministic seeding, checkpoints/resume (minimal), MLflow runs/artifacts
- Performance: loader tuning hooks (batch size, num_workers), quick profiling starting points
- Serving: FastAPI endpoint (ready for batching), p95 SLO target (describe in README)
- Repro: Dockerfiles for train/serve; GitHub Actions builds

**Results (example)**
- Training wall-clock (demo): 23.4m → 15.1m (AMP + loader tuning)
- Inference p95 (demo): 180ms → 92ms (batching=16, max_wait=8ms)

## Run
```bash
# train (local)
pip install -r requirements.txt
python train/train.py

# train (docker)
docker build -f Dockerfile.train -t train .
docker run -v $PWD/mlruns:/app/mlruns train

# serve
docker build -f Dockerfile.serve -t serve .
docker run -p 8000:8000 serve
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"x":[0.1, -0.2, 0.5]}'