"""Exercise the recovery stream boundary without accessing production assets."""

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from upstream_remote_weekend_http1_download_v1 import HTTP1Download


class HTTP1DownloadTests(unittest.TestCase):
    url = 'https://api.github.com/repos/mquan/netflix_challenge/releases/assets/123'

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        gh = self.directory / 'gh'
        gh.write_text(
            '#!/bin/sh\n'
            '[ "$GODEBUG" = http2client=0 ] && [ "$1" = api ] && '
            '[ "$3" = -H ] && [ "$4" = "Accept: application/octet-stream" ] || exit 57\n'
            "printf '\\001\\012\\377'\n"
            'exit "${FIXTURE_GH_EXIT:-0}"\n',
            encoding='utf-8',
        )
        gh.chmod(0o700)
        self.assertEqual(shutil.which('gh', path=str(self.directory)), str(gh))

    def download(self, exit_code):
        with patch.dict(os.environ, PATH=str(self.directory), GODEBUG='http2client=1',
                        FIXTURE_GH_EXIT=str(exit_code)):
            with (self.directory / 'stderr.log').open('wb') as log:
                stream = HTTP1Download(self.url, log)
                try:
                    self.assertEqual(stream.read(1) + stream.read(8), b'\x01\n\xff')
                    self.assertEqual(stream.read(1), b'')
                finally:
                    stream.close()

    def test_exact_bytes_and_http1_child_environment(self):
        self.download(0)

    def test_truncated_transfer_child_exit_is_a_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'release download failed'):
            self.download(42)

    def test_rejects_foreign_and_unpinned_asset_route(self):
        for url in (self.url + '?ignored=1', self.url + '/more',
                    self.url.replace('netflix_challenge', 'other'), 'https://example.org/123'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                HTTP1Download(url, None)


if __name__ == '__main__':
    unittest.main()
