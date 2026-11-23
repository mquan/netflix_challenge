"""HTTP/1.1 download for a separately owned full remote return recovery."""

import os
import re
import subprocess

from upstream_remote15h_native_stream import Download


ASSET_URL = re.compile(r'https://api\.github\.com/repos/mquan/netflix_challenge/releases/assets/[0-9]+\Z')


class HTTP1Download(Download):
    """Keep the original streamed bytes and exit checks with HTTP/2 disabled."""

    def __init__(self, url, log):
        if not ASSET_URL.fullmatch(url):
            raise ValueError('Exact own repository release asset URL required')
        env = dict(os.environ, GODEBUG='http2client=0')
        self.child = subprocess.Popen(
            ['gh', 'api', url, '-H', 'Accept: application/octet-stream'],
            stdout=subprocess.PIPE, stderr=log, env=env,
        )
