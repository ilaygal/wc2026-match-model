import requests, re

headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
r = requests.get("https://www.winner.co.il/assets/index-0M-SlZTs.js", headers=headers, timeout=15)

auth = re.findall(r"(?:Authorization|X-Api-Key|apikey|api_key|token)[^a-zA-Z0-9]{1,5}([a-zA-Z0-9_\-\.]{20,80})", r.text, re.I)
print("Auth tokens:", auth[:10])

betdata = re.findall(r"betdatac\.winner\.co\.il[^\s\"']{0,80}", r.text)
print("Betdata paths:", list(set(betdata))[:10])

# find SignalR hub paths or REST prefixes
hubs = re.findall(r"[/\"]([a-zA-Z0-9/_-]{2,40}Lines[a-zA-Z0-9/_-]{0,30})", r.text)
print("Lines paths:", list(set(hubs))[:10])

# find any /v2/ paths
v2 = re.findall(r"[\"'](/v2/[a-zA-Z0-9/_-]{3,60})[\"']", r.text)
print("v2 paths:", list(set(v2))[:15])
