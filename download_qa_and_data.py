import os
import urllib.request
import truststore

truststore.inject_into_ssl()

def download_stsb():
    os.makedirs("data", exist_ok=True)
    stsb_path = os.path.join("data", "stsbenchmark.tsv.gz")
    url = "https://sbert.net/datasets/stsbenchmark.tsv.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp, open(stsb_path, "wb") as f:
        f.write(resp.read())
    print(f"Downloaded STS-B to {stsb_path} ({os.path.getsize(stsb_path)} bytes)")

if __name__ == "__main__":
    download_stsb()
