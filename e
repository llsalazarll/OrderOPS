[1mdiff --git a/api/main.py b/api/main.py[m
[1mindex 902cbf0..508716b 100644[m
[1m--- a/api/main.py[m
[1m+++ b/api/main.py[m
[36m@@ -1,3 +1,4 @@[m
[32m+[m
 """Order Prediction API — main module.[m
 [m
 Provides:[m
[36m@@ -17,7 +18,7 @@[m [mfrom pathlib import Path[m
 import joblib[m
 import pandas as pd[m
 from fastapi import FastAPI[m
[31m-from prometheus_client import Counter[m
[32m+[m[32mfrom prometheus_client import Counter, Histogram[m
 from prometheus_fastapi_instrumentator import Instrumentator[m
 [m
 from . import dataset, models[m
[36m@@ -35,12 +36,26 @@[m [mapp = FastAPI([m
 [m
 Instrumentator().instrument(app).expose(app)[m
 [m
[32m+[m[32m# Total prediction counter[m
 prediction_counter = Counter([m
     "order_predictions_total",[m
     "Total number of order predictions",[m
     ["result"],[m
 )[m
 [m
[32m+[m[32m# Prediction confidence histograms[m
[32m+[m[32mpass_probability_histogram = Histogram([m
[32m+[m[32m    "order_prediction_pass_probability",[m
[32m+[m[32m    "Distribution of predicted PASS probabilities",[m
[32m+[m[32m    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),[m
[32m+[m[32m)[m
[32m+[m
[32m+[m[32mfail_probability_histogram = Histogram([m
[32m+[m[32m    "order_prediction_fail_probability",[m
[32m+[m[32m    "Distribution of predicted FAIL probabilities",[m
[32m+[m[32m    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),[m
[32m+[m[32m)[m
[32m+[m
 # --------------------------------------------------[m
 # Sub-routers[m
 # --------------------------------------------------[m
[36m@@ -51,17 +66,11 @@[m [mapp.include_router(dataset.router, tags=["Dataset"])[m
 # --------------------------------------------------[m
 # Load the default model[m
 # --------------------------------------------------[m
[31m-# Resolve the model path relative to the project root, not the current[m
[31m-# working directory. This makes the API safe to launch from any directory[m
[31m-# (uvicorn, gunicorn, a CI runner, or the Docker image) and also makes[m
[31m-# the path explicit in the trained-model artifact download layout used[m
[31m-# by the CI pipeline.[m
 [m
 PROJECT_ROOT = Path(__file__).resolve().parent.parent[m
 MODEL_PATH = PROJECT_ROOT / "models" / "model_a_random_forest.joblib"[m
 [m
[31m-# Allow override via env var (useful for the A/B testing endpoint and[m
[31m-# for swapping the default model in non-prod environments).[m
[32m+[m[32m# Allow override via environment variable[m
 if os.environ.get("MODEL_PATH"):[m
     MODEL_PATH = Path(os.environ["MODEL_PATH"])[m
 [m
[36m@@ -73,7 +82,6 @@[m [mif not MODEL_PATH.exists():[m
 [m
 model = joblib.load(MODEL_PATH)[m
 [m
[31m-[m
 # --------------------------------------------------[m
 # Root + health[m
 # --------------------------------------------------[m
[36m@@ -104,8 +112,14 @@[m [mdef predict(order: OrderRequest):[m
     pass_probability = float(probability[0])[m
 [m
     result = "FAIL" if prediction == 1 else "PASS"[m
[32m+[m
[32m+[m[32m    # Count prediction result[m
     prediction_counter.labels(result=result).inc()[m
 [m
[32m+[m[32m    # Record prediction confidence[m
[32m+[m[32m    pass_probability_histogram.observe(pass_probability)[m
[32m+[m[32m    fail_probability_histogram.observe(fail_probability)[m
[32m+[m
     return {[m
         "prediction": int(prediction),[m
         "result": result,[m
