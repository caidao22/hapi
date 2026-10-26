import requests
from pathlib import Path

# Base pattern for ECMWF GloFAS threshold files
base_url_pattern = (
    "https://confluence.ecmwf.int/download/attachments/242067380/"
    "flood_threshold_glofas_v4_rl_{rl:.1f}.nc?version=1&api=v2&download=true"
    )

# Return levels for which files exist
return_levels = [1.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]

# Directory for downloads
output_dir = Path("glofas_aux_data")
output_dir.mkdir(parents=True, exist_ok=True)

def download_file(url: str, dest: Path):
    print(f"Downloading {url} → {dest}")
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print(f"Completed: {dest}")

def main():
    for rl in return_levels:
        url = base_url_pattern.format(rl=rl)
        dest = output_dir / f"flood_threshold_glofas_v4_rl_{rl:.1f}.nc"
        download_file(url, dest)

if __name__ == "__main__":
    main()

