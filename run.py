"""Install, build, and serve Final Project locally with one command."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parent
ENV = ROOT / '.venv-web'
PYTHON = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
FRONT = ROOT / 'frontend'


def fingerprint(files):
    digest = hashlib.sha256()
    for path in sorted(files):
        if path.is_file():
            digest.update(path.relative_to(ROOT).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def setup_python():
    if not PYTHON.exists():
        if sys.version_info[:2] == (3, 11):
            python = [sys.executable]
        elif shutil.which('python3.11'):
            python = ['python3.11']
        elif os.name == 'nt' and shutil.which('py'):
            python = ['py', '-3.11']
        elif shutil.which('uv'):
            python = [subprocess.check_output(['uv', 'python', 'find', '3.11'], text=True).strip()]
        else:
            raise SystemExit('Install Python 3.11 and run this script with it.')
        subprocess.run([*python, '-m', 'venv', str(ENV)], check=True)
    requirements = ROOT / 'backend/requirements.txt'
    key = fingerprint([requirements, ROOT / 'requirements-inference.txt'])
    stamp = ENV / 'requirements.sha256'
    if not stamp.exists() or stamp.read_text() != key:
        print('Installing workspace dependencies...', flush=True)
        subprocess.run([str(PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check',
                        '-r', str(requirements)], check=True)
        stamp.write_text(key)


def build_frontend():
    deps = [FRONT / 'package.json', FRONT / 'package-lock.json']
    key = fingerprint([*deps, FRONT / 'index.html', FRONT / 'analysis/index.html',
                       FRONT / 'vite.config.js', *FRONT.glob('src/**/*'), *FRONT.glob('public/**/*')])
    stamp = FRONT / 'dist/build.sha256'
    if (stamp.exists() and stamp.read_text() == key and
            all((FRONT / 'dist' / f).is_file() for f in ['index.html', 'analysis/index.html'])):
        return
    npm = shutil.which('npm')
    if not npm:
        raise SystemExit('Install Node.js 22.12+ with npm, then retry.')
    dep_stamp = FRONT / 'node_modules/deps.sha256'
    if not dep_stamp.exists() or dep_stamp.read_text() != fingerprint(deps):
        subprocess.run([npm, 'ci', '--workspaces=false', '--include=dev', '--no-audit', '--no-fund'], cwd=FRONT, check=True)
        dep_stamp.write_text(fingerprint(deps))
    subprocess.run([npm, '--workspaces=false', 'run', 'build'], cwd=FRONT, check=True)
    stamp.write_text(key)


def serve(args):
    import uvicorn
    from backend.app import app, MODELS
    from backend.reliability import all_seed_policy, policy
    from src.models.checkpoints import SEEDS, seed_checkpoint

    policy()
    all_seed_policy()
    print('Checking 21 checkpoints for seven models across three seeds...', flush=True)
    def fetch(item):
        name, seed = item
        for attempt in range(3):
            try:
                return seed_checkpoint(name, seed)
            except RuntimeError:
                if attempt == 2:
                    raise
                print(f'Retrying download for {name}...', flush=True)
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            list(pool.map(fetch, [(name, seed) for seed in SEEDS for name in MODELS]))
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
    url = f'http://127.0.0.1:{args.port}/analysis/'
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=args.port))

    def announce():
        while not server.started:
            if server.should_exit:
                return
            time.sleep(0.1)
        print(f'Open {url}  |  Stop with Ctrl+C', flush=True)
        if not args.no_browser:
            webbrowser.open(url)

    threading.Thread(target=announce, daemon=True).start()
    server.run()


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Choose a port between 1 and 65535.')
    if os.environ.pop('BRAINSCAN_LAUNCH_READY', '') and Path(sys.prefix).resolve() == ENV.resolve():
        serve(args)
        return
    setup_python()
    build_frontend()
    subprocess.run([str(PYTHON), str(ROOT / 'run.py'), *sys.argv[1:]], check=True,
                   env={**os.environ, 'BRAINSCAN_LAUNCH_READY': '1'})


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as exc:
        sys.exit(f'Command failed: {exc.cmd}. Check the output above and try again.')
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
