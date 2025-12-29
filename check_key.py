import os, urllib.request, traceback
k = os.getenv("OPENAI_API_KEY")
print("repr:", repr(k))
print("len:", len(k) if k else 0)
if k:
    print("prefix:", k[:12])
    print("suffix:", k[-12:])
    print("last10_ord:", [ord(c) for c in k[-10:]])
try:
    req = urllib.request.Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {k}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        print("status", resp.status)
        print(resp.read().decode()[:500])
except Exception:
    traceback.print_exc()
