import os
import shutil
import zipfile
from pathlib import Path

def extract_multipart_zip():
    downloads_dir = Path(r"C:\Users\r9700\Downloads")
    extracted_dir = Path(r"d:\final_project_2\data")
    
    parts = sorted(downloads_dir.glob("MMRDR.zip.*"))
    if not parts:
        print("No multi-part ZIP files found in Downloads.")
        return

    combined_zip = downloads_dir / "MMRDR_combined.zip"
    
    print(f"Combining {len(parts)} parts into {combined_zip}...")
    try:
        with open(combined_zip, "wb") as wfd:
            for f in parts:
                print(f"Reading {f.name}...")
                with open(f, "rb") as fd:
                    shutil.copyfileobj(fd, wfd)
                    
        print(f"Extracting combined archive to {extracted_dir}...")
        extracted_dir.mkdir(parents=True, exist_ok=True)
        # We don't import tqdm to keep this script simple and dependency-free
        with zipfile.ZipFile(combined_zip, 'r') as zip_ref:
            members = zip_ref.namelist()
            total = len(members)
            for i, member in enumerate(members):
                zip_ref.extract(member, extracted_dir)
                if (i + 1) % 1000 == 0 or (i + 1) == total:
                    print(f"Extracted {i + 1}/{total} files...")
                    
        print("Extraction complete.")
    finally:
        if combined_zip.exists():
            print("Cleaning up combined zip file.")
            combined_zip.unlink()

if __name__ == "__main__":
    extract_multipart_zip()
