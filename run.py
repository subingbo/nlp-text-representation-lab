# -*- coding: utf-8 -*-
"""一键启动：启动 FastAPI（同时托管已构建的前端），待服务就绪后自动打开浏览器。

用法：
    python run.py
环境变量：
    PORT=8000           监听端口
    NLP_NO_BROWSER=1    不自动打开浏览器
    NLP_PRELOAD_BERT=0  启动时不预热 BERT（第一次调用时再加载）
"""
from __future__ import annotations

import os
import threading
import time
import urllib.request
import webbrowser


def _open_browser_when_ready(url: str) -> None:
    health = f"{url}/api/health"
    for _ in range(160):
        try:
            with urllib.request.urlopen(health, timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    else:
        return
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001
        pass


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    url = f"http://{host}:{port}"

    if not os.path.exists(os.path.join("web", "dist", "index.html")):
        print("[文本表示实验台] 还没有找到 web/dist。请先在 web/ 目录执行 npm install && npm run build，或直接双击 start.bat。")

    print("=" * 62)
    print("  文本表示实验台 · NLP 课程实验")
    print(f"  浏览器访问：{url}")
    print("  按 Ctrl + C 停止服务")
    print("=" * 62)

    if os.environ.get("NLP_NO_BROWSER", "0") != "1":
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    uvicorn.run("app.main:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
