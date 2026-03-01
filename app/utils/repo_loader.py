import tempfile
import shutil
from pathlib import Path
from git import Repo
from pathlib import Path

def prepare_repo(repo_url: str = None, local_path: str = None, exclude_patterns=None):
    tmpdir = None
    if repo_url:
        tmpdir = tempfile.mkdtemp(prefix="repo_clone_")
        Repo.clone_from(repo_url, tmpdir)
        base_path = Path(tmpdir)
    elif local_path:
        base_path = Path(local_path).resolve()
        # p = Path("C:/Users/Admin/OneDrive/Desktop/demo-repo")
        # print('base',base_path)
        # print(p.exists())   # Should return True
        # print(p.is_dir())
        if not base_path.exists():
            raise FileNotFoundError(f"Local path not found: {local_path}")
    else:
        raise ValueError("Either repo_url or local_path must be provided")

    excludes = set(exclude_patterns or [".git", "node_modules"])
    return base_path, tmpdir, excludes

def cleanup_repo(tmpdir: str):
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)
