"""A stand-in for VeneerCmd, run as a script by test_source_process.py.

Takes VeneerCmd's options and prints what it prints. The environment variable FAKE says how it
behaves, and FAKE_ARGS, if set, names a file to write the arguments to. Like VeneerCmd, it takes no
notice of the end of its input, and listens on both IPv4 and IPv6. The failure texts are from real runs.
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

FAKE = os.environ.get('FAKE', 'ok')
STACK = '   at Example.Loader.Load(String name)\n   at Example.Program.Main(String[] args)'


def say(text, to=None):
    (to or sys.stdout).buffer.write((text + '\n').encode('cp1252', errors='replace'))
    (to or sys.stdout).flush()


def serve(port, scenario, ready=True, pid=True, answer=None):
    """Serve on this port, or a free one if it is 0. Returns the port."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status = {'PID': os.getpid(), 'Scenario': scenario} if answer is None else answer
            if not pid:
                del status['PID']
            if self.path == '/ready' and not ready:
                self.reply(503, {})
            else:
                self.reply(200, status)

        def reply(self, code, body):
            content = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    class V4(HTTPServer):
        allow_reuse_address = False

    class V6(V4):
        address_family = socket.AF_INET6

    first = V4(('127.0.0.1', port), Handler)
    port = first.server_address[1]
    for server in (first, V6(('::1', port), Handler)):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return port


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', type=int)
    parser.add_argument('-s', action='store_true')
    parser.add_argument('-m')
    parser.add_argument('-l')
    parser.add_argument('project')
    args = parser.parse_args()
    if os.environ.get('FAKE_ARGS'):
        with open(os.environ['FAKE_ARGS'], 'w', encoding='utf-8') as f:
            json.dump(sys.argv[1:], f)

    if FAKE == 'no-dotnet':
        say('You must install .NET to run this application.\n\nApp: C:\\Example\\Example.exe\nArchitecture: x64\n'
            'Failed to resolve hostfxr.dll [not found]. Error code: 0x80008083', sys.stderr)
        return 0x80008083 - 2**32
    say('Loading plugins\nPlugins loaded (0/0)')
    if FAKE == 'fail-early':
        say('Unhandled exception. System.IO.FileNotFoundException: Could not load Example.dll\n' + STACK, sys.stderr)
        return 1

    say('Opening project file: ' + args.project)
    say('Loading project')
    if FAKE == 'fail-open':
        say('No row with the given identifier exists[X#1]\n' + STACK)
        say('Unhandled exception: No row with the given identifier exists[X#1]\n' + STACK)
        return 0
    if FAKE == 'multi-line':
        say('Unhandled exception: There was an error opening the specified project:\nExample.rsproj\n\n'
            'The database is damaged\n' + STACK + '\nafter the stack')
        return 0
    if FAKE == 'slow':
        time.sleep(600)

    scenario = 'Other' if FAKE == 'other-scenario' else args.m or 'Scenario 1'
    say('Project Loaded\nExample\n' + scenario)
    if FAKE == 'late-cause':
        say('[10.51.30] COULD NOT START VENEER')
        time.sleep(0.5)
        say('[10.51.30] Failed to bind to the address\n[10.51.30] ' + STACK)
        time.sleep(600)
    if FAKE == 'no-server':
        say('[10:51:30 AM] COULD NOT START VENEER\n[10:51:30 AM] Failed to bind to the address\n[10:51:30 AM] ' + STACK)
        time.sleep(600)
    if FAKE == 'no-port':
        say('[10:51:30 AM] Veneer does not have permission to accept local-only connections on port 1\n'
            '[10:51:30 AM] COULD NOT START VENEER ON PORT 1')
        time.sleep(600)
    if FAKE == 'port-taken':
        say('[10:51:30 AM] Started Source RESTful Service on http port:%d' % args.p)
        args.p = 0
    port = serve(args.p, scenario, ready=FAKE != 'not-ready', pid=not FAKE.startswith('no-pid'))
    if FAKE != 'no-pid-unannounced':
        say('[10:51:30 AM] Started Source RESTful Service on http port:%d' % port)
    time.sleep(600)


if __name__ == '__main__':
    sys.exit(main())
