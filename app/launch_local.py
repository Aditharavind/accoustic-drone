"""Linux and source launcher. Imports only the local package and installed dependencies."""
import os
import runpy
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path[:0]=[str(root),str(root/'code')]
if __name__=='__main__':
    import open_window
    port=int(os.environ.get("PORT",7864))
    if '--check' in sys.argv:
        runpy.run_path(str(root/'check_model.py'),run_name='__main__')
    elif open_window.existing(port):
        open_window.open_browser(port)
    else:
        runpy.run_path(str(root/'app.py'),run_name='__main__')
