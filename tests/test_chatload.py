"""bench.chatload without a server. python -m unittest tests.test_chatload"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bench import chatload


class ChatloadTest(unittest.TestCase):
    def test_cache_round_trip_with_unicode_line_separators(self):
        # ShareGPT contains U+2028, U+2029, U+0085, \x1c ... which str.splitlines() treats as breaks.
        odd = 'a\u2028b\u2029c\x85d\x1ce\x0bf\rg'
        convs = [dict(conversations=[{'from': 'human', 'value': f'{odd} {i}'}, {'from': 'gpt', 'value': 'ok'},
                                     {'from': 'human', 'value': 'next'}]) for i in range(5)]
        with TemporaryDirectory() as d:
            data = Path(d) / 'sg.json'
            data.write_text(json.dumps(convs), encoding='utf-8')
            first = chatload._sessions(data)                  # parses JSON, writes the cache
            second = chatload._sessions(data)                 # reads the cache
            self.assertEqual(first, second)
            self.assertEqual(len(second), 5)
            self.assertEqual(second[0], [f'{odd} 0', 'next'])
            rows = chatload.make_rows(data, 1.0, 30)
            self.assertTrue(rows)


if __name__ == '__main__':
    unittest.main()
