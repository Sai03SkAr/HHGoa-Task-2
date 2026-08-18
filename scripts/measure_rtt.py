"""Measure network RTT to each API provider.

Reproduces the evidence behind D-007. Runnable with no API keys.
    python scripts/measure_rtt.py
"""

import socket
import ssl
import statistics
import time

HOSTS = {
    "Sarvam (api.sarvam.ai)": "api.sarvam.ai",
    "ElevenLabs (api.elevenlabs.io)": "api.elevenlabs.io",
    "Groq (api.groq.com)": "api.groq.com",
    "reference: google.com": "google.com",
}


def handshake_ms(host: str, port: int = 443, n: int = 7):
    tcp, tls = [], []
    ctx = ssl.create_default_context()
    for _ in range(n):
        try:
            t0 = time.perf_counter()
            s = socket.create_connection((host, port), timeout=8)
            t1 = time.perf_counter()
            w = ctx.wrap_socket(s, server_hostname=host)
            t2 = time.perf_counter()
            tcp.append((t1 - t0) * 1000)
            tls.append((t2 - t0) * 1000)
            w.close()
        except Exception as e:
            return None, None, f"{type(e).__name__}: {e}"
        time.sleep(0.05)
    return statistics.median(tcp), statistics.median(tls), None


def main():
    print(f"{'provider':38s} {'TCP(ms)':>9s} {'TCP+TLS(ms)':>12s}")
    print("-" * 62)
    for label, host in HOSTS.items():
        tcp, tls, err = handshake_ms(host)
        if err:
            print(f"{label:38s} {'ERR':>9s}  {err[:30]}")
        else:
            print(f"{label:38s} {tcp:9.1f} {tls:12.1f}")


if __name__ == "__main__":
    main()
