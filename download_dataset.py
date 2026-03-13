"""
Download the OpenCows2021 identification dataset from Bristol Research Data Repository.
Structure: RGB/{cow_id}/{session_id}/{images}.jpg
Estimated: ~301 cow IDs, ~32k images, ~1.1 GB
"""

import os
import re
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

BASE_URL = "https://data.bris.ac.uk/datasets/4vnrca7qw1642qlwxjadp87h7/Sub-levels/Identification/Train/RGBDCows2020/Identification/RGB/"
SPLIT_JSON_URL = "https://data.bris.ac.uk/datasets/4vnrca7qw1642qlwxjadp87h7/Sub-levels/Identification/Train/RGBDCows2020/Identification/single_train_valid_test_splits.json"
SAVE_DIR = os.path.join(os.path.dirname(__file__), "data", "RGB")
WORKERS = 8


def parse_links(html):
    return [l for l in re.findall(r'<a href="([^"]+)">', html)
            if l != "../" and l != ".." and not l.startswith("/")]


def get_session():
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s


def list_dir(url, session):
    r = session.get(url, timeout=30)
    r.raise_for_status()
    return parse_links(r.text)


def download_file(args):
    url, save_path, session = args
    if os.path.exists(save_path):
        return "skip"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    r = session.get(url, timeout=30, stream=True)
    r.raise_for_status()
    with open(save_path, "wb") as f:
        for chunk in r.iter_content(8192):
            f.write(chunk)
    return "ok"


def collect_all_files(session):
    print("Scanning cow IDs...")
    cow_ids = [l.rstrip("/") for l in list_dir(BASE_URL, session)]
    print(f"  Found {len(cow_ids)} cow IDs")

    all_files = []
    for cow_id in tqdm(cow_ids, desc="Scanning"):
        cow_url = BASE_URL + cow_id + "/"
        try:
            session_ids = list_dir(cow_url, session)
        except Exception as e:
            print(f"\n  Warning: {cow_id}: {e}")
            continue
        for sess in session_ids:
            sess_url = cow_url + sess
            try:
                files = list_dir(sess_url, session)
            except Exception as e:
                print(f"\n  Warning: {cow_id}/{sess}: {e}")
                continue
            for fname in files:
                if fname.endswith(".jpg") or fname.endswith(".png"):
                    furl = sess_url + fname
                    local = os.path.join(SAVE_DIR, cow_id, sess.rstrip("/"), fname)
                    all_files.append((furl, local))

    return all_files


def download_split_json(session):
    save_path = os.path.join(os.path.dirname(SAVE_DIR), "single_train_valid_test_splits.json")
    if os.path.exists(save_path):
        print(f"Split JSON already exists: {save_path}")
        return
    print("Downloading train/val/test split JSON...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    r = session.get(SPLIT_JSON_URL, timeout=30)
    r.raise_for_status()
    with open(save_path, "wb") as f:
        f.write(r.content)
    print(f"  Saved to {save_path}")


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    session = get_session()

    download_split_json(session)

    all_files = collect_all_files(session)
    total = len(all_files)
    print(f"\nTotal images found: {total}")
    print(f"Estimated size:     ~{total * 33000 / 1e9:.2f} GB")
    print(f"Save directory:     {SAVE_DIR}")
    print(f"Parallel threads:   {WORKERS}\n")

    skipped = downloaded = errors = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        tasks = [(url, path, session) for url, path in all_files]
        futures = {executor.submit(download_file, t): t for t in tasks}
        with tqdm(total=total, desc="Downloading", unit="img") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result == "skip":
                        skipped += 1
                    else:
                        downloaded += 1
                except Exception as e:
                    url, path, _ = futures[future]
                    tqdm.write(f"Error: {url}: {e}")
                    errors += 1
                pbar.update(1)

    print(f"\nDone!")
    print(f"  Downloaded: {downloaded}")
    print(f"  Skipped (already existed): {skipped}")
    print(f"  Errors: {errors}")
    print(f"  Data at: {SAVE_DIR}")


if __name__ == "__main__":
    main()
