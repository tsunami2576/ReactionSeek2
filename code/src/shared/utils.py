"""核心工具函数模块"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    return REPO_ROOT


def load_env(env_path: Optional[str] = None) -> None:
    """加载 .env 文件"""
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path or str(repo_root() / ".env"))
    except Exception:
        pass


def get_llm_client(base_url: Optional[str], api_key: Optional[str], model: Optional[str] = None):
    """创建统一 LLM 客户端（支持 OpenAI / ZhipuAI）"""
    from src.extraction.llm_client import create_llm_client
    return create_llm_client(base_url, api_key, model)


# 向后兼容别名
get_openai_client = get_llm_client


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_join(*parts: str) -> str:
    return os.path.normpath(os.path.join(*parts))


def name_to_smiles_via_cactus(name: str, timeout: float = 10.0) -> Optional[str]:
    """通过 NCI Cactus 服务将化学名称解析为 SMILES"""
    if not name:
        return None
    url = f"https://cactus.nci.nih.gov/chemical/structure/{quote_plus(name.strip())}/SMILES"
    req = Request(url, headers={"User-Agent": "ReactionSeek/0.1"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode("utf-8").strip()
            return data if data else None
    except (HTTPError, URLError, TimeoutError, OSError):
        return None


def _detect_data_root() -> Path:
    """检测数据根目录"""
    if env_root := os.environ.get("DATA_ROOT"):
        return Path(env_root)
    for candidate in [Path(os.getcwd()) / "data", repo_root() / "data"]:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return Path("/app/data")


DEFAULT_DATA_ROOT = _detect_data_root()
