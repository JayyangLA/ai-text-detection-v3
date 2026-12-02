"""Explicit opt-in HTTP adapter. Not used by offline verification."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from workflow import TransportFailure


class HTTPTransport:
    def __init__(self, base_url, api_key, *, interval=0.75, timeout=120, opener=urllib.request.urlopen):
        if not base_url.startswith('https://'):
            raise ValueError('HTTPS endpoint required')
        if not api_key or not api_key.strip():
            raise ValueError('API key missing')
        if interval < 0 or timeout <= 0:
            raise ValueError('Invalid transport timing')
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.key = api_key.strip()
        self.interval, self.timeout, self.opener = interval, timeout, opener
        self.last_request = 0.0

    def send(self, payload, context):
        time.sleep(max(0.0, self.interval - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        request = urllib.request.Request(self.url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                                         headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'}, method='POST')
        try:
            with self.opener(request, timeout=self.timeout) as response:
                try:
                    return json.loads(response.read().decode('utf-8'))
                except (ValueError, UnicodeError):
                    raise TransportFailure('invalid_response_json', fatal=True, billing_uncertain=True)
        except urllib.error.HTTPError as error:
            code = error.code
            error.close()
            raise TransportFailure('http_' + str(code), retryable=code in [408, 429, 500, 502, 503, 504],
                                   fatal=code in [401, 403, 404], http_status=code, billing_uncertain=code >= 500)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            raise TransportFailure('network_error', retryable=True, billing_uncertain=True)

