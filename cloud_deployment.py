import time
import pandas as pd
import sagemaker
from sagemaker.huggingface import HuggingFaceModel
import boto3
import os
import requests

# ============================
# 1. AWS SETUP
# ============================
role = "arn:aws:iam::160110134321:role/SageMakerExecutionRole"
region = "us-west-2"

sess = sagemaker.Session(boto_session=boto3.Session(region_name=region))

# ============================
# 2. DEFINE HUGGING FACE MODEL
# ============================
huggingface_model = HuggingFaceModel(
    model_data="s3://marbert-model-bucket3/model.tar.gz",
    role=role,
    transformers_version="4.28.1",
    pytorch_version="2.0.0",
    py_version="py310",
    sagemaker_session=sess
)

# ============================
# 3. DEPLOY REAL-TIME ENDPOINT
# ============================
predictor = huggingface_model.deploy(
    initial_instance_count=1,
    instance_type="ml.t2.medium",
)

endpoint_name = predictor.endpoint_name
endpoint_url = (
    f"https://runtime.sagemaker.{region}.amazonaws.com/"
    f"endpoints/{endpoint_name}/invocations"
)

# ============================
# NETWORK LATENCY (HTTP ONLY)
# ============================
def measure_network_http_latency(url):
    """Measure HTTP HEAD round-trip latency."""
    start = time.time()
    try:
        requests.head(url, timeout=5)
    except:
        pass
    end = time.time()
    return round(end - start, 4)

# ============================
# CLOUD INFERENCE LATENCY
# ============================
def measure_cloud_inference(predictor, text):
    """Measure full round-trip cloud inference and return response + latency."""
    start = time.time()
    response = predictor.predict({"inputs": text})
    end = time.time()
    return response, round(end - start, 4)

# ============================
# 4. LOAD TEXT FILES
# ============================
files = {
    "Short": "short.txt",
    "Medium": "medium.txt",
    "Long": "large.txt"
}

def read_file_lines(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

results = []

# ============================
# 5. RUN TESTS
# ============================
print("\n===================================")
print(" Measuring Network Latency (HTTP per request)")
print("===================================\n")

print("\n===================================")
print(" Running Cloud Inference Tests")
print("===================================\n")

for label, filename in files.items():
    if not os.path.exists(filename):
        print(f"❌ File not found: {filename}")
        continue

    texts = read_file_lines(filename)
    print(f"\n▶ Running {label} group ({len(texts)} texts)")

    latencies = []

    for i, text in enumerate(texts, 1):

        # Measure network latency for this specific request
        http_latency = measure_network_http_latency(endpoint_url)

        # Measure cloud inference latency + get model output
        response, cloud_latency = measure_cloud_inference(predictor, text)

        # Extract model answer + confidence
        if isinstance(response, list) and len(response) > 0 and isinstance(response[0], dict):
            answer = response[0].get("label", "")
            confidence = response[0].get("score", "")
        else:
            answer = ""
            confidence = ""

        latencies.append(cloud_latency)

        # Save results
        results.append({
            "Group": label,
            "Text_ID": f"{label}_{i}",
            "Input_Text": text,
            "Model_Answer": answer,
            "Confidence": confidence,
            "Cloud_Inference_Latency_s": cloud_latency,
            "HTTP_Latency_s": http_latency
        })

        print(
            f"[{label}_{i}] Cloud: {cloud_latency}s | "
            f"HTTP: {http_latency}s | "
            f"City: {answer} "
        )

    avg_latency = round(sum(latencies) / len(latencies), 4)
    total_latency = round(sum(latencies), 4)

    print(f"→ {label}: total = {total_latency}s, avg = {avg_latency}s")

# ============================
# 6. SAVE RESULTS
# ============================
df = pd.DataFrame(results)
df.to_csv("cloud_latency_results_full.csv", index=False, encoding="utf-8-sig")

print("\n✅ Saved results → cloud_latency_results_full.csv")

summary = (
    df.groupby("Group")
    .agg(
        sentences=("Text_ID", "count"),
        avg_cloud_s=("Cloud_Inference_Latency_s", "mean"),
        avg_http_s=("HTTP_Latency_s", "mean"),
        avg_confidence=("Confidence", "mean")
    )
    .reset_index()
)

summary = summary.round(4)

print("\n=== Summary Table ===")
print(summary.to_string(index=False))

# ============================
# 7. CLEAN UP
# ============================
predictor.delete_endpoint()
print("\n✅ Endpoint deleted. Cloud inference complete.")
