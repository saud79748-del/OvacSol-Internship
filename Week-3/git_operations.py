"""
Script: git_operations.py
Stages files and commits the Week-3 project using Dulwich.
"""

import os
from dulwich.repo import Repo
from dulwich.porcelain import add, commit, remote_add

repo_path = os.path.dirname(os.path.abspath(__file__))

# Initialize Git Repo if not exists
try:
    repo = Repo(repo_path)
except Exception:
    repo = Repo.init(repo_path)

# Stage all files in repository
add(repo_path, paths=None)

# Commit staged changes
commit_message = b"Add Phase 3 - Week 3: Mathematics Foundations Toolkit project and visual charts"
try:
    commit_id = commit(
        repo_path, 
        message=commit_message, 
        author=b"Saud Ahmed <saud79748@gmail.com>",
        committer=b"Saud Ahmed <saud79748@gmail.com>"
    )
    print(f" Successfully committed Week-3 project! Commit ID: {commit_id.decode('utf-8')[:8]}")
except Exception as e:
    print(f" Commit status: {e}")

# Configure remote origin
remote_url = "https://github.com/saud79748-del/Week-3.git"
try:
    remote_add(repo, "origin", remote_url)
    print(f" Remote origin configured: {remote_url}")
except Exception as e:
    print(f" Remote configuration status: {e}")
