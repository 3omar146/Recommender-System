"""Everything about DagsHub is in this file.

- Every training run is logged to the MLflow page of your DagsHub repo (settings, scores, weights).
- The latest weights go to the repo's storage bucket, so the laptop and teammates can download them.

It needs ONE thing: your DagsHub token, saved under the name DAGSHUB_TOKEN.
  Kaggle:  Add-ons > Secrets
  Laptop:  the .env file
Optional: DAGSHUB_OWNER (whose repo it is) and DAGSHUB_REPO (its name).

If there's no token, or DagsHub is down, training still works. It just isn't logged.
"""
import contextlib
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path, PurePosixPath

from common import ART_DIR, RES_DIR, ROOT, judged_by_hand, load_json

DEFAULT_REPO = "nlp-recommender"
EXPERIMENT = "recommender"
_state = {"tried": False, "on": False, "owner": None, "repo": None}


def setting(name):
    """Look for a setting in the environment, then Kaggle secrets, then the .env file."""
    value = os.environ.get(name, "").strip()
    if not value and os.path.exists("/kaggle"):
        try:
            from kaggle_secrets import UserSecretsClient
            value = (UserSecretsClient().get_secret(name) or "").strip()
        except Exception:
            value = ""
    env_file = ROOT / ".env"
    if not value and env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, _, text = line.partition("=")
            if key.strip() == name:
                value = text.strip().strip("\"'")
    return "" if value.lower().startswith(("your-", "paste-")) else value


def _short(error):
    return f"{type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}"


def connect():
    """Log in to DagsHub once. Returns True if it worked."""
    if _state["tried"]:
        return _state["on"]
    _state["tried"] = True
    token = setting("DAGSHUB_TOKEN")
    if not token:
        print("DagsHub is OFF: no DAGSHUB_TOKEN found (Kaggle: Add-ons > Secrets, laptop: the .env file).\n"
              "Training still works, but nothing is logged or uploaded.")
        return False
    os.environ["DAGSHUB_USER_TOKEN"] = token
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "3")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")
    os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
    os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "when_required")
    try:
        import dagshub
        from dagshub.common import config
        from dagshub.common.api.repo import RepoAPI, RepoNotFoundError
        from dagshub.common.api.user import UserAPI
        config.token = token
        me = UserAPI.get_user_from_token(token).username
        owner, repo = setting("DAGSHUB_OWNER") or me, setting("DAGSHUB_REPO") or DEFAULT_REPO
        try:
            RepoAPI(f"{owner}/{repo}").get_repo_info()
        except RepoNotFoundError:
            if owner != me:
                raise RuntimeError(f"{owner}/{repo} doesn't exist, or {me} isn't a collaborator on it yet")
            from dagshub.upload import create_repo
            create_repo(repo, private=True)
            print(f"created a private DagsHub repo: {owner}/{repo}")
        dagshub.init(repo_owner=owner, repo_name=repo, mlflow=True)
        import mlflow
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(EXPERIMENT)
        _state.update(on=True, owner=owner, repo=repo)
        print(f"DagsHub is ON: {config.host}/{owner}/{repo}  (runs: {config.host}/{owner}/{repo}.mlflow)")
    except Exception as error:
        hint = " Your DAGSHUB_TOKEN looks wrong or expired." if "401" in str(error) or "not valid" in str(error) else ""
        print("DagsHub is OFF, could not connect." + hint, _short(error))
    return _state["on"]


# ---------------------------------------------------------------- logging runs
class _Log:
    """Sends scores and files to MLflow. A network problem never stops the training."""

    def __init__(self, on):
        self.on = on

    def _try(self, function, *args, **kwargs):
        if self.on:
            try:
                return function(*args, **kwargs)
            except Exception as error:
                self.on = False
                print("  (DagsHub logging stopped for this run.", _short(error) + ")")

    def params(self, values):
        self._try(lambda: _mlflow().log_params(values))

    def metrics(self, values, step=None):
        self._try(lambda: _mlflow().log_metrics({k: float(v) for k, v in values.items()}, step=step))

    def files(self, paths):
        for path in paths:
            if Path(path).exists():
                self._try(lambda p=path: _mlflow().log_artifact(str(p)))


def _mlflow():
    import mlflow
    return mlflow


@contextlib.contextmanager
def run(name, params=None):
    """Use as:  with tracking.run("lstm", params) as log: log.metrics({...})"""
    log = _Log(connect())
    def begin():
        if _mlflow().active_run():        # left over from a cell that was stopped halfway
            _mlflow().end_run(status="KILLED")
        _mlflow().start_run(run_name=name)

    log._try(begin)
    started = log.on
    log.params(params or {})
    try:
        yield log
    except BaseException:
        if started:
            log.on = True
            log._try(lambda: _mlflow().end_run(status="FAILED"))
        raise
    if started:
        log.on = True
        log._try(lambda: _mlflow().end_run())


# ---------------------------------------------------------------- sharing the weights
def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _local_files():
    """Everything in artifacts/ and results/, as {"artifacts/rnn.pt": path}."""
    files = {}
    for folder in (ART_DIR, RES_DIR):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not path.name.startswith(".") and path.suffix != ".part":
                files[f"{folder.name}/{path.relative_to(folder).as_posix()}"] = path
    return files


def _fingerprint():
    path = ART_DIR / "data_info.json"
    return load_json(path)["fingerprint"] if path.exists() else None


def _bucket():
    import dagshub
    return dagshub.get_repo_bucket_client(f"{_state['owner']}/{_state['repo']}", flavor="boto")


def _remote_manifest(client):
    from botocore.exceptions import ClientError
    try:
        return json.loads(client.get_object(Bucket=_state["repo"], Key="manifest.json")["Body"].read())
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in ("NoSuchKey", "NoSuchBucket", "404", "NotFound"):
            return {"data": None, "files": {}}
        raise


def upload(force=False):
    """Send new and changed files from artifacts/ and results/ to DagsHub."""
    if not connect():
        return False
    try:
        client = _bucket()
        remote = _remote_manifest(client)
        if remote["data"] not in (None, _fingerprint()):
            if not force:
                print("NOT uploaded. The files on DagsHub were made from a different products.csv, so the rows\n"
                      "wouldn't line up. If yours is the right one, run tracking.upload(force=True).")
                return False
            remote = {"data": None, "files": {}}
        sent = {}
        for name, path in _local_files().items():
            entry = {"md5": _md5(path), "size": path.stat().st_size}
            if remote["files"].get(name) != entry:
                client.upload_file(Filename=str(path), Bucket=_state["repo"], Key=name)
                sent[name] = entry
        if not force:      # read the list again, in case a teammate uploaded in the meantime
            remote = _remote_manifest(client)
        manifest = {"data": _fingerprint(), "files": {**remote["files"], **sent}}
        client.put_object(Bucket=_state["repo"], Key="manifest.json", Body=json.dumps(manifest, indent=1).encode())
        print(f"uploaded {len(sent)} new or changed files to DagsHub ({sum(e['size'] for e in sent.values())/1e6:.0f} MB)")
        return True
    except Exception as error:
        print("Upload to DagsHub failed.", _short(error))
        return False


def _safe_target(name):
    """Only allow files inside artifacts/ and results/."""
    parts = PurePosixPath(name).parts
    if len(parts) < 2 or parts[0] not in ("artifacts", "results") or ".." in parts or "\\" in name or ":" in name:
        raise ValueError(f"unexpected file name: {name}")
    return {"artifacts": ART_DIR, "results": RES_DIR}[parts[0]].joinpath(*parts[1:])


def _only_for_training(name):
    """Files the demo never opens. Skipping them makes the laptop download a lot smaller."""
    file = PurePosixPath(name).name
    return "_names.np" in file or "sequences.npy" in file


def _fetch(client, name, part, entry, tries=12):
    """Download one file. If the connection drops, carry on from where it stopped."""
    from dagshub.common.api.repo import RepoAPI
    size, last_error = entry["size"], None
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have > size or (have == size and _md5(part) != entry["md5"]):
            part.unlink()                      # leftovers from an older version of this file
            have = 0
        if have == size:
            return
        try:
            if attempt % 3 == 2:               # every third try, use DagsHub's other download address
                part.write_bytes(RepoAPI(f"{_state['owner']}/{_state['repo']}").get_storage_file(f"s3/{_state['repo']}/{name}"))
            else:
                wanted = {"Range": f"bytes={have}-"} if have else {}
                answer = client.get_object(Bucket=_state["repo"], Key=name, **wanted)
                resumed = answer["ResponseMetadata"]["HTTPStatusCode"] == 206
                with open(part, "ab" if resumed else "wb") as file:
                    while chunk := answer["Body"].read(65536):
                        file.write(chunk)
                        print(f"\r  {name}  {min(file.tell() / max(size, 1), 1):.0%} of {size / 1e6:.1f} MB", end="", flush=True)
        except Exception as error:
            last_error = error
        now = part.stat().st_size if part.exists() else 0
        if now == size:
            return                             # we have every byte, whatever the server said at the end
        if now > size or (last_error is None and now > 0):
            return                             # a teammate replaced this file with a newer one
        print(f"\r  {name}: the connection dropped at {now / 1e6:.1f} of {size / 1e6:.1f} MB, trying again", flush=True)
        time.sleep(min(2 ** attempt, 15) if now == have else 1)
    raise ConnectionError(f"could not download {name}. {_short(last_error) if last_error else ''}")


def download(everything=True):
    """Get every file that's missing or out of date. everything=False skips what only training needs."""
    if not connect():
        return False
    client = _bucket()
    files = _remote_manifest(client)["files"]
    if not files:
        print("Nothing on DagsHub yet. Train the models on Kaggle first.")
        return False
    if not everything:
        files = {name: entry for name, entry in files.items() if not _only_for_training(name)}
    kept = {name for name in files if judged_by_hand(_safe_target(name))}
    if kept:
        print("Your marks in the judging sheet are safe, that file is left alone. Rename it to get a new empty one.")
    todo = {name: entry for name, entry in files.items()
            if name not in kept and not (_safe_target(name).exists() and _md5(_safe_target(name)) == entry["md5"])}
    print(f"{len(todo)} files to download, {sum(e['size'] for e in todo.values()) / 1e6:.0f} MB")
    try:
        parts = {}
        for name, entry in todo.items():
            target = _safe_target(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            parts[target] = target.with_name(target.name + ".part")
            _fetch(client, name, parts[target], entry)
            print(f"\r  {name}  {entry['size'] / 1e6:.1f} MB" + " " * 20, flush=True)
    except ConnectionError as error:
        print(f"\nThe download stopped: {error}\nRun this again. It continues from where it stopped.")
        return False
    for target, part in parts.items():       # switch only when everything is here, so versions never mix
        os.replace(part, target)
    print(f"done: {len(todo)} downloaded, {len(files) - len(todo)} already up to date")
    return True


# ---------------------------------------------------------------- plan B, without DagsHub
def make_zip():
    """Pack artifacts/ and results/ into one zip you can download from Kaggle's Output tab."""
    path = ROOT / "nlp_artifacts.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, file in _local_files().items():
            z.write(file, name)
    print(f"{path.name}: {path.stat().st_size/1e6:.0f} MB")
    return path


def open_zip(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        for name in names:
            target = _safe_target(name)
            if judged_by_hand(target):
                print(f"{target.name} has your marks in it, so it is left alone")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
    print(f"unpacked {len(names)} files")
