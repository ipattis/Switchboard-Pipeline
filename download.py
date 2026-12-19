import concurrent.futures
import hashlib
import json
import pathlib
import subprocess

repos = {
    "ink": (
        "mlx-community/Inkling-2-Mini-oQ4e-mtp",
        "3eea042751cd296b7266628a8342c1749242e1fe",
    ),
    "gem": (
        "mlx-community/gemma-4-26B-A4B-it-4bit",
        "0d77464eeb233a2da68ebf9d7dc4edaac7db956d",
    ),
}


def fetch(job):
    url, path, f = job
    path = path / f["rfilename"]
    tmp = path.with_suffix(path.suffix + ".part")
    if path.exists() and path.stat().st_size == f["size"]:
        return
    print("start", path, f["size"], flush=True)
    subprocess.run(
        ["curl", "-fLsS", "--retry", "5", "-C", "-", "-o", str(tmp), url + path.name],
        check=True,
    )
    assert tmp.stat().st_size == f["size"]
    if "lfs" in f:
        with tmp.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == f["lfs"]["sha256"]
    tmp.rename(path)
    print("done", path, flush=True)


jobs = []
for name, (repo, rev) in repos.items():
    path = pathlib.Path("models") / name
    path.mkdir(exist_ok=True)
    meta = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
            ]
        )
    )
    for f in meta["siblings"]:
        if (
            f["rfilename"].endswith((".json", ".jinja", ".md", ".safetensors"))
            and "/" not in f["rfilename"]
        ):
            jobs.append((f"https://huggingface.co/{repo}/resolve/{rev}/", path, f))
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch, sorted(jobs, key=lambda x: x[2]["size"])))
