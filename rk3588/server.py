"""Launch the pinned third-party llama-server for Qwen3-8B on RK3588."""
import argparse
import os
from pathlib import Path
import platform
import resource
import subprocess


def build_command(args):
    return [str(args.llama_dir / 'build/bin/llama-server'),
            '--model', str(args.model), '--alias', 'Qwen3-8B',
            '--host', args.host, '--port', str(args.port),
            '--ctx-size', str(args.context), '--predict', str(args.max_new_tokens),
            '--threads', '4', '--parallel', '1', '--jinja',
            '--reasoning', 'off', '--chat-template-kwargs', '{"enable_thinking":false}']


def launch_environment(llama_dir):
    env = os.environ.copy()
    directories = [llama_dir / 'build/bin', llama_dir / 'ggml/src/ggml-rknpu2/libs']
    env['LD_LIBRARY_PATH'] = ':'.join(str(p) for p in directories) + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env.setdefault('RKNPU_HYBRID', 'W8A8_STANDARD')
    return env


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llama-dir', type=Path, default=root / 'third_party/rk-llama.cpp')
    parser.add_argument('--model', type=Path, default=Path.home() / 'models/Qwen3-8B/Qwen3-8B-Q8_0.gguf')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8088)
    parser.add_argument('--context', type=int, default=2048)
    parser.add_argument('--max-new-tokens', type=int, default=768)
    args = parser.parse_args()
    if platform.machine() not in ('aarch64', 'arm64'):
        parser.error('Run this NPU launcher on the RK3588 board, not the x86 laptop')
    args.llama_dir = args.llama_dir.expanduser().resolve()
    args.model = args.model.expanduser().resolve()
    executable = args.llama_dir / 'build/bin/llama-server'
    if not executable.is_file() or not os.access(executable, os.X_OK):
        parser.error('Build the server first: bash rk3588/setup_llama.sh')
    if not args.model.is_file():
        parser.error('Missing GGUF model; run bash rk3588/download_model.sh')
    if not 0 < args.max_new_tokens < args.context:
        parser.error('context must exceed positive max-new-tokens')
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    desired = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, desired), hard))
    env = launch_environment(args.llama_dir)
    devices = subprocess.run([str(executable), '--list-devices'], env=env,
                             capture_output=True, text=True, timeout=30)
    if devices.returncode or 'RKNPU' not in devices.stdout + devices.stderr:
        parser.error('RKNPU backend not available; check build, driver and device permissions')
    os.execvpe(str(executable), build_command(args), env)


if __name__ == '__main__':
    main()
