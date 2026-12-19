"""Open only this installation's local monitor in an app-style browser window."""
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request
import webbrowser

def existing(port):
    try:
        no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with no_proxy.open(f"http://127.0.0.1:{port}/config",timeout=.9) as response:
            c=json.load(response)
        return any(x.get("props",{}).get("value")=="This PC · CPU" for x in c["components"])
    except (OSError,ValueError,KeyError):
        return False

def open_browser(port):
    url=f"http://127.0.0.1:{port}"
    print("Monitor ready at",url,flush=True)
    if os.getenv("SKYEAR_NO_WINDOW")=="1":
        return
    for parent in ("ProgramFiles(x86)","ProgramFiles","LOCALAPPDATA"):
        folder=os.getenv(parent)
        if not folder:continue
        for exe in ("Microsoft/Edge/Application/msedge.exe","Google/Chrome/Application/chrome.exe"):
            browser=Path(folder)/exe
            if browser.is_file():
                subprocess.Popen([str(browser),"--app="+url,"--window-size=1360,940"])
                return
    webbrowser.open(url)

def when_ready(port):
    def wait():
        for _ in range(180):
            if existing(port):
                open_browser(port)
                return
            time.sleep(.65)
        print("Open http://127.0.0.1:"+str(port)+" in your browser.",flush=True)
    threading.Thread(target=wait,daemon=True).start()
